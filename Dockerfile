# syntax=docker/dockerfile:1
#
# Environment of the paper: Python 3.10, CUDA 13.0, PyTorch 2.13.0,
# causal-conv1d 1.7.0 and mamba-ssm 2.3.1.
#
# Build:
#   docker build -t calce-soh .
#
# Run (needs nvidia-container-toolkit on the host):
#   docker run --gpus all -it --rm --shm-size=8g -v $(pwd):/workspace calce-soh

# The devel image is needed: causal-conv1d and mamba-ssm are compiled with nvcc.
FROM nvidia/cuda:13.0.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV MLFLOW_ALLOW_FILE_STORE=true

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-dev \
        python3-pip \
        git \
        ninja-build \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Make `python` and `pip` point at Python 3.10
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && python -m pip install --upgrade pip

WORKDIR /workspace

# PyTorch for CUDA 13.0, the version of the base image
RUN pip install --no-cache-dir pillow==12.3.0
RUN pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 \
        --index-url https://download.pytorch.org/whl/cu130

# Build tools for the two packages below
RUN pip install --no-cache-dir packaging==26.3 ninja==1.13.0
ENV MAX_JOBS=8

# --no-build-isolation: compile against the PyTorch installed above
RUN pip install --no-cache-dir --no-build-isolation causal-conv1d==1.7.0
RUN git clone --recursive --branch v2.3.1 \
        https://github.com/state-spaces/mamba.git /opt/mamba
RUN cd /opt/mamba && pip install --no-build-isolation --verbose .

# Other packages, in the versions of the paper. The last line reads the raw
# Excel files and runs the notebook.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
        numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 scikit-learn==1.7.2 joblib==1.5.3 triton==3.7.1 \
        openpyxl nbconvert ipykernel

CMD ["/bin/bash"]
