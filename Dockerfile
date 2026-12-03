# Include Python
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

# Define your working directory
WORKDIR /

# Configure LD_LIBRARY_PATH
ENV LD_LIBRARY_PATH="/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cublas/lib"

# Install relevant packages 
RUN apt update
RUN apt install -y ffmpeg

# Install python packages
# pyannote.audio 4.x (speaker-diarization-community-1) needs torch >= 2.8
RUN pip3 install ivrit[all]==0.2.6 pyannote.audio==4.2.0 torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 torchcodec==0.7.0 huggingface-hub==0.36.0 runpod

RUN python3 -c 'import faster_whisper; m = faster_whisper.WhisperModel("ivrit-ai/whisper-large-v3-turbo-ct2")'
RUN python3 -c 'import faster_whisper; m = faster_whisper.WhisperModel("ivrit-ai/yi-whisper-large-v3-turbo-ct2")'
RUN python3 -c 'import faster_whisper; m = faster_whisper.WhisperModel("large-v3-turbo")'
RUN python3 -c 'from speechbrain.inference.speaker import EncoderClassifier; EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")'

# Add your file
ADD infer.py community_diarization.py ./

# Call your file when your container starts
CMD [ "python", "-u", "/infer.py" ]

