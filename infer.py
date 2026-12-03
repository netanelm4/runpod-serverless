import dataclasses
import queue
import sys
import threading
import runpod
import ivrit
import logging

# ── Runtime fixes for pyannote diarization ───────────────────────────────────
# 1. ivrit 0.2.6 / 0.2.7: ivrit/diarization.py uses `np` in
#    PyannoteDiarizationEngine._match_speaker_to_interval but imports numpy only
#    under TYPE_CHECKING, so diarize=True with diarization_args.engine='pyannote'
#    fails with "NameError: name 'np' is not defined" after the whole
#    transcription ran. Remove once an ivrit release imports numpy at module level.
import numpy
import ivrit.diarization
ivrit.diarization.np = numpy

# 2. torch >= 2.6 loads checkpoints with weights_only=True; the pyannote
#    pipeline needs these classes allowed (the Dockerfile does the same when it
#    pre-downloads the model, but that runs in a separate process).
import torch
from pyannote.audio.core.task import Problem, Resolution, Specifications
torch.serialization.add_safe_globals([Problem, Resolution, Specifications, torch.torch_version.TorchVersion])

_SENTINEL = object()
MAX_BATCH_SIZE = 20

def _json_safe(value):
    """Convert numpy scalars/arrays to plain Python values.

    RunPod rejects a stream chunk that json can't serialize. With pyannote
    diarization, the progress events carry a numpy int64: pyannote's inference
    hook reports `completed` from an np.arange loop, which ivrit passes on as
    extra.step_completed ("Object of type int64 is not JSON serializable").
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
        current_model = ivrit.load_model(engine=engine, model=model_name, local_files_only=True)
    else:
        print(f'Reusing existing model: {engine} with {model_name}')

    q = queue.Queue()

    def on_progress(event):
        q.put({"type": "progress", "data": _json_safe(event)})

    transcribe_args['on_progress'] = on_progress
    diarize = transcribe_args.get('diarize', False)

    def producer():
        try:
            if diarize:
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

if not torch.cuda.is_available():
    print("GPU health check failed: CUDA not available", flush=True)
    sys.exit(1)

runpod.serverless.start({"handler": transcribe, "return_aggregate_stream": True})

