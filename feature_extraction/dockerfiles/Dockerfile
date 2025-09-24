# ---------- 1. Base image -----------------------------------------------------
FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-devel

# ---------- 2. OS-level dependencies -----------------------------------------
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential  git  curl  ca-certificates \
	libgl1 \
    && rm -rf /var/lib/apt/lists/*

# ---------- 3. Python ---------------------------------------------------------
# Faster wheels + reproducible builds
ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# ---------- 4. Application code ----------------------------------------------
WORKDIR /workspace
RUN git clone --depth 1 https://github.com/mahmoodlab/TRIDENT.git trident
WORKDIR /workspace/trident

RUN pip install -e .

RUN pip uninstall -y opencv-python && pip install opencv-python-headless

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libtiff-tools rsync && rm -rf /var/lib/apt/lists/*
