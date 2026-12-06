import dataclasses
import faulthandler
import logging
import os
import queue
import sys
import threading
import time

import numpy
import runpod
import torch
import ivrit
import ivrit.utils

import community_diarization

# Diarization engine 'pyannote' is served by community_diarization (pyannote
# speaker-diarization-community-1): ivrit's own pyannote engine is written for
# pyannote.audio 3.x and cannot run with the 4.x this image installs. Engine
# 'ivrit' still runs inside ivrit.
COMMUNITY_ENGINE = 'pyannote'
STALL_TRACE_SECS = 90

_SENTINEL = object()
MAX_BATCH_SIZE = 20

def _json_safe(value):
    """Convert numpy scalars/arrays to plain Python values.

    RunPod rejects a stream chunk that json can't serialize. With pyannote
    diarization, the progress events carry a numpy int64: pyannote's inference
    hook reports `completed` from an np.arange loop, which the diarization hook
    (community_diarization.speech_turns) passes on as extra.step_completed
    ("Object of type int64 is not JSON serializable").
    Segments cross the same check, and other engines can put numpy scalars
    (e.g. float32 word probabilities) in them, so both payloads go through here.
    """
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, numpy.generic):
        return value.item()
    if isinstance(value, numpy.ndarray):
        return value.tolist()
    return value

# Global variables to track the currently loaded model
current_model = None

def transcribe(job):
    engine = job['input'].get('engine', 'faster-whisper')
    model_name = job['input'].get('model', None)
    is_streaming = job['input'].get('streaming', False)

    if not engine in ['faster-whisper', 'stable-whisper']:
        yield { "error" : f"engine should be 'faster-whisper' or 'stable-whisper', but is {engine} instead." }

    if not model_name:
        yield { "error" : "Model not provided." }

    # Get the API key from the job input
    api_key = job['input'].get('api_key', None)

    # Extract transcribe_args from job input
    transcribe_args = job['input'].get('transcribe_args', None)

    # Validate that transcribe_args contains either blob or url
    if not transcribe_args:
        yield { "error" : "transcribe_args field not provided." }
    
    if not ('blob' in transcribe_args or 'url' in transcribe_args):
        yield { "error" : "transcribe_args must contain either 'blob' or 'url' field." }

    # While a job runs, print every thread's stack to the log every 90s, so a
    # stall shows where it is (a job used to hang silently until the timeout).
    faulthandler.dump_traceback_later(STALL_TRACE_SECS, repeat=True)
    try:
        yield from _transcribe(engine, model_name, is_streaming, transcribe_args)
    finally:
        faulthandler.cancel_dump_traceback_later()

def _transcribe(engine, model_name, is_streaming, transcribe_args):
    stream_gen = transcribe_core(engine, model_name, transcribe_args)

    if is_streaming:
        for entry in stream_gen:
            yield entry
    else:
        result = [entry for entry in stream_gen]
        yield { 'result' : result }

def transcribe_core(engine, model_name, transcribe_args):
    print('Transcribing...')

    global current_model

    different_model = (not current_model) or (current_model.engine != engine or current_model.model != model_name)

    if different_model:
        print(f'Loading new model: {engine} with {model_name}')
        started = time.time()
        current_model = ivrit.load_model(engine=engine, model=model_name, local_files_only=True)
        print(f'Model loaded in {time.time() - started:.1f}s')
    else:
        print(f'Reusing existing model: {engine} with {model_name}')

    q = queue.Queue()

    def on_progress(event):
        q.put({"type": "progress", "data": _json_safe(event)})

    transcribe_args['on_progress'] = on_progress
    diarize = transcribe_args.get('diarize', False)

    diarization_engine = (transcribe_args.get('diarization_args') or {}).get('engine')

    def producer():
        try:
            if diarize and diarization_engine == COMMUNITY_ENGINE:
                segs = transcribe_then_diarize(transcribe_args)
            elif diarize:
                res = current_model.transcribe(**transcribe_args)
                segs = res['segments']
            else:
                transcribe_args['stream'] = True
                segs = current_model.transcribe(**transcribe_args)
            for s in segs:
                q.put({"type": "segments", "data": [_json_safe(dataclasses.asdict(s))]})
        except Exception as e:
            q.put(e)
        finally:
            q.put(_SENTINEL)

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()

    try:
        while True:
            item = q.get()
            if item is _SENTINEL:
                break
            if isinstance(item, Exception):
                raise item

            batch = [item]
            while len(batch) < MAX_BATCH_SIZE and not q.empty():
                try:
                    more = q.get_nowait()
                    if more is _SENTINEL:
                        yield batch
                        return
                    if isinstance(more, Exception):
                        yield batch
                        raise more
                    batch.append(more)
                except queue.Empty:
                    break
            yield batch
    finally:
        thread.join()

def transcribe_then_diarize(transcribe_args):
    """Transcribe with ivrit (no diarization), then label words with community-1.

    Only num_speakers / min_speakers / max_speakers are read from
    diarization_args; ivrit-specific keys (checkpoint_path, use_auth_token,
    device) do not apply to community-1 and are ignored.
    """
    # load first: a missing HF_TOKEN or unaccepted model conditions fail before the transcription runs
    started = time.time()
    print('Loading diarization pipeline...')
    community_diarization.load_pipeline()
    print(f'Diarization pipeline ready in {time.time() - started:.1f}s')
    args = dict(transcribe_args)
    diarization_args = args.pop('diarization_args', None) or {}
    args['diarize'] = False
    # one local copy of the audio, read by both whisper and pyannote
    path = ivrit.utils.get_audio_file_path(url=args.pop('url', None), blob=args.pop('blob', None), verbose=args.get('verbose', False))
    try:
        print(f'Audio downloaded ({os.path.getsize(path)} bytes); transcribing...')
        started = time.time()
        segments = current_model.transcribe(path=path, **args)['segments']
        print(f'Transcribed {len(segments)} segments in {time.time() - started:.1f}s; diarizing...')
        started = time.time()
        turns = community_diarization.speech_turns(
            ivrit.utils.load_audio(path),
            num_speakers=diarization_args.get('num_speakers'),
            min_speakers=diarization_args.get('min_speakers'),
            max_speakers=diarization_args.get('max_speakers'),
            on_progress=args.get('on_progress'),
        )
        print(f'Diarized {len(turns)} speaker turns in {time.time() - started:.1f}s')
    finally:
        os.remove(path)
    return community_diarization.assign_speakers(segments, turns)

if not torch.cuda.is_available():
    print("GPU health check failed: CUDA not available", flush=True)
    sys.exit(1)

runpod.serverless.start({"handler": transcribe, "return_aggregate_stream": True})

