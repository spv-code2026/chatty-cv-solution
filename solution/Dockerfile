FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy onnxruntime opencv-python-headless

WORKDIR /solution
COPY run /solution/run
COPY tasks /solution/tasks
COPY models /solution/models
RUN chmod +x /solution/run

