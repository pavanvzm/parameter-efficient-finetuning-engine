# =============================================================================
# Dockerfile for Parameter-Efficient Fine-Tuning Engine
# =============================================================================
# Multi-stage build: base → dev → runtime
#
# Build:
#   docker build -t peft-engine .
#
# Run (training):
#   docker run --gpus all -v $(pwd):/workspace peft-engine train --model_id meta-llama/Llama-2-7b-hf
#
# Run (API server):
#   docker run --gpus all -p 8000:8000 peft-engine serve
# =============================================================================

# ---- Base Stage ----
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04 AS base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=100 \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    python3.10 \
    python3.10-dev \
    python3-pip \
    python3-venv \
    libopenmpi-dev \
    openssh-client \
    openssh-server \
    vim \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic links for python3
RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/python3.10 /usr/bin/python3

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# ---- Dependency Stage ----
FROM base AS dependencies

# Copy requirements first for better caching
COPY requirements.txt /tmp/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    -r /tmp/requirements.txt

# Install additional CUDA-optimized packages
RUN pip install --no-cache-dir \
    xformers==0.0.25.post1 \
    flash-attn==2.5.7 \
    --no-build-isolation

# ---- Dev Stage ----
FROM dependencies AS dev

# Install development dependencies
RUN pip install --no-cache-dir \
    pytest pytest-cov pytest-mock pytest-xdist \
    black isort mypy ruff \
    mkdocs mkdocs-material

# Copy project code
WORKDIR /workspace
COPY . /workspace/

# Install project in development mode
RUN pip install -e ".[dev,api,eval,docs]"

# Default command
CMD ["python", "-c", "from src.utils.logging_utils import get_logger; logger = get_logger(__name__); logger.info('PEFT Engine ready')"]

# ---- Runtime Stage ----
FROM dependencies AS runtime

WORKDIR /workspace
COPY . /workspace/

# Install project
RUN pip install -e ".[api,eval]"

# Create non-root user
RUN useradd -m -u 1000 peftuser && \
    chown -R peftuser:peftuser /workspace
USER peftuser

# Default entry point
ENTRYPOINT ["python", "-m", "scripts.train"]
CMD ["--help"]
