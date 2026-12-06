"""Speaker diarization with pyannote/speaker-diarization-community-1.

ivrit's own pyannote engine targets pyannote.audio 3.x (it passes
`use_auth_token`, which 4.x removed), so it cannot load community-1. This
module runs the community-1 pipeline directly and labels the words of
already-transcribed ivrit segments.

It uses the pipeline's *exclusive* diarization (one speaker at a time), which
pyannote provides for aligning diarization with transcription timestamps.

The model is gated on Hugging Face: the worker needs HF_TOKEN (a read token
of an account that accepted the model's conditions) to download it on first
use.
"""
import os
import time

import torch
from huggingface_hub import snapshot_download
from ivrit.utils import emit_progress
from pyannote.audio import Pipeline

CHECKPOINT = "pyannote/speaker-diarization-community-1"
SAMPLE_RATE = 16000
# A word that overlaps no speech turn takes the nearest turn within this gap.
NEAREST_TURN_MAX_GAP_SECS = 1.0

_pipeline = None


def load_pipeline():
    """The community-1 pipeline on the GPU, loaded (and downloaded) once per worker."""
    global _pipeline
    if _pipeline is None:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError(f"HF_TOKEN is not set; it is required to download {CHECKPOINT}.")
        # each step logged separately: the job used to stall somewhere in here
        started = time.time()
        local_dir = snapshot_download(CHECKPOINT, token=token)
        print(f"Downloaded {CHECKPOINT} in {time.time() - started:.1f}s", flush=True)
        started = time.time()
        pipeline = Pipeline.from_pretrained(local_dir, token=token)
        print(f"Built the diarization pipeline in {time.time() - started:.1f}s", flush=True)
        started = time.time()
        _pipeline = pipeline.to(torch.device("cuda"))
        print(f"Moved the diarization pipeline to the GPU in {time.time() - started:.1f}s", flush=True)
    return _pipeline


def speech_turns(waveform, num_speakers, min_speakers, max_speakers, on_progress):
    """Exclusive speaker turns for a mono float32 waveform at 16kHz: [(start, end, speaker)]."""

    # Same progress events ivrit's pyannote engine emitted (pyannote hook → on_progress).
    def hook(step_name, step_artifact, file=None, total=None, completed=None):
        emit_progress(
            on_progress,
            phase="diarization",
            step=step_name,
            step_fraction=completed / total if total else 0.0,
            description=f"Diarization: {step_name}",
            step_completed=completed,
            step_total=total,
        )

    output = load_pipeline()(
        {"waveform": torch.from_numpy(waveform[None, :]), "sample_rate": SAMPLE_RATE},
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        hook=hook,
    )
    return [
        (float(turn.start), float(turn.end), str(speaker))
        for turn, _, speaker in output.exclusive_speaker_diarization.itertracks(yield_label=True)
    ]


def _speaker_for(turns, start, end):
    """Speaker with the largest overlap with [start, end], else the nearest turn within the max gap."""
    overlap = {}
    for t_start, t_end, speaker in turns:
        shared = min(t_end, end) - max(t_start, start)
        if shared > 0:
            overlap[speaker] = overlap.get(speaker, 0.0) + shared
    if overlap:
        return max(overlap, key=overlap.get)
    best, best_gap = None, NEAREST_TURN_MAX_GAP_SECS
    for t_start, t_end, speaker in turns:
        gap = t_start - end if t_start >= end else start - t_end
        if 0 <= gap <= best_gap:
            best, best_gap = speaker, gap
    return best


def assign_speakers(segments, turns):
    """Set word.speaker on every word and segment.speakers to the segment's main speaker (by word time)."""
    for seg in segments:
        time_by_speaker = {}
        for word in seg.words:
            word.speaker = _speaker_for(turns, word.start, word.end)
            if word.speaker:
                time_by_speaker[word.speaker] = time_by_speaker.get(word.speaker, 0.0) + (word.end - word.start)
        main = max(time_by_speaker, key=time_by_speaker.get) if time_by_speaker else _speaker_for(turns, seg.start, seg.end)
        seg.speakers = [main] if main else []
    return segments
