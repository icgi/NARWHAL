#FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

WORKDIR /resources

RUN apt-get update && apt-get install -y \
rsync \
git \
build-essential \
python3-dev \
wget \
curl \
python3-pip

RUN pip install --upgrade pip setuptools wheel packaging

ENV CUDA_HOME=/usr/local/cuda
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

COPY requirements.txt .
RUN pip install -r requirements.txt
COPY scispacy_requirements.txt .
RUN pip install -r scispacy_requirements.txt
RUN pip install hydra-core --upgrade

WORKDIR /REG2025
COPY . /REG2025

RUN pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz
RUN python3 download_model.py