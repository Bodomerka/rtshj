FROM nvidia/cuda:12.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    python3.10-venv \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3.10 /usr/bin/python

WORKDIR /workspace

COPY pyproject.toml .
RUN pip install --upgrade pip && \
    pip install -e ".[dev]"

# Verify JAX sees GPU
RUN python -c "import jax; print(f'JAX devices: {jax.devices()}')"

COPY . .

CMD ["python", "scripts/train.py"]
