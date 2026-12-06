# Include Python
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

# pyannote usage telemetry off (it would report audio durations of client sessions)
ENV PYANNOTE_METRICS_ENABLED=false

# Hugging Face downloads over plain HTTPS, not the Xet transfer client: jobs
# stalled until the 10-minute timeout right before the gated community-1
# download (suspected Xet hang; the stage logs in infer.py confirm or rule it out)
ENV HF_HUB_DISABLE_XET=1

# Single-threaded OpenBLAS (numpy/scipy linear algebra). Loading community-1's
# PLDA (pyannote/audio/utils/vbx.py: np.linalg.inv on a small matrix) hung
# forever in OpenBLAS's thread pool on the GPU workers. The matrices here are
# tiny, so one thread costs nothing; whisper (ctranslate2) and torch keep their
# own threading.
ENV OPENBLAS_NUM_THREADS=1

# Define your working directory
WORKDIR /

# Configure LD_LIBRARY_PATH
ENV LD_LIBRARY_PATH="/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cublas/lib"

# Install relevant packages 
RUN apt update
RUN apt install -y ffmpeg

# Install python packages
RUN pip3 install ivrit[all]==0.2.6 pyannote.audio==4.2.0 torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 torchcodec==0.7.0 huggingface-hub==0.36.0 runpod
# LD_LIBRARY_PATH above assumes the base image's Python 3.11; fail the build here, not at runtime, if that changes
RUN test -d /opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib && test -d /opt/conda/lib/python3.11/site-packages/nvidia/cublas/lib

RUN python3 -c 'import faster_whisper; m = faster_whisper.WhisperModel("ivrit-ai/whisper-large-v3-turbo-ct2")'
RUN python3 -c 'import faster_whisper; m = faster_whisper.WhisperModel("ivrit-ai/yi-whisper-large-v3-turbo-ct2")'
RUN python3 -c 'import faster_whisper; m = faster_whisper.WhisperModel("large-v3-turbo")'
RUN python3 -c 'from speechbrain.inference.speaker import EncoderClassifier; EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")'

# Add your file
ADD infer.py community_diarization.py ./

# Call your file when your container starts
CMD [ "python", "-u", "/infer.py" ]

