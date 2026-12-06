# Bangkok CCTV Image Analysis — one image for pipeline, scrapers, notebooks and dashboard
# Build:  docker compose build
# Pinned to Debian bookworm: the package names below (libglib2.0-0) are known to work
# there; plain 3.12-slim can move to a newer Debian.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics

# System libraries: OpenCV (libgl1, libglib2.0-0), building wheels; curl and git for shell use
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libgl1 libglib2.0-0 curl git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch first, so ultralytics doesn't pull the multi-GB CUDA build.
# (Docker on macOS has no GPU access anyway — run heavy YOLO jobs on Colab/GPU if needed.)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

# Python dependencies (cached layer: only rebuilds when requirements.txt changes).
# The trailing "-e ." line is installed later, after the source is copied.
COPY requirements.txt .
RUN grep -v '^-e' requirements.txt > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

# Project source, installed in editable mode (src/bkk_cctv)
COPY . .
RUN pip install --no-deps -e .

# Run as a normal user, not root. uid 1000 is the first user on most Linux hosts, so files
# written to the mounted project folder stay yours (Docker Desktop maps any uid).
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 8501 8888
CMD ["bash"]
