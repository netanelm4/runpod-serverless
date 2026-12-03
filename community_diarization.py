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

CHECKPOINT = "pyannote/speaker-diarization-community-1"
SAMPLE_RATE = 16000
# A word that overlaps no speech turn takes the nearest turn within this gap.
NEAREST_TURN_MAX_GAP_SECS = 1.0

_pipeline = None


def _load_pipeline():
    global _pipeline
    if _pipeline is None:
        import torch
        from pyannote.audio import Pipeline

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError(f"HF_TOKEN is not set; it is required to download {CHECKPOINT}.")
        pipeline = Pipeline.from_pretrained(CHECKPOINT, token=token)
        if pipeline is None:
            raise RuntimeError(f"Could not load {CHECKPOINT}; check that HF_TOKEN's account accepted the model's conditions.")
        _pipeline = pipeline.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return _pipeline


def speech_turns(waveform, num_speakers=None, min_speakers=None, max_speakers=None):
    """Exclusive speaker turns for a mono float32 waveform at 16kHz: [(start, end, speaker)]."""
    import torch

    output = _load_pipeline()(
        {"waveform": torch.from_numpy(waveform[None, :]), "sample_rate": SAMPLE_RATE},
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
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
    """Set word.speaker on every timed word and segment.speakers to the segment's main speaker."""
    for seg in segments:
        time_by_speaker = {}
        for word in seg.words:
            if word.start is None or word.end is None:
                continue
            word.speaker = _speaker_for(turns, word.start, word.end)
            if word.speaker:
                time_by_speaker[word.speaker] = time_by_speaker.get(word.speaker, 0.0) + max(word.end - word.start, 0.0)
        main = max(time_by_speaker, key=time_by_speaker.get) if time_by_speaker else _speaker_for(turns, seg.start, seg.end)
        seg.speakers = [main] if main else []
    return segments
