# Reproducible container with two Python environments:
#   /opt/venv-main      main pipeline (LightGBM, statistics, Chronos-T5)
#   /opt/venv-lagllama  official Lag-Llama implementation
# Build:  docker build -t retail-forecasting .
# Run:    docker run --gpus all -v $PWD/data:/work/data -v $PWD/outputs:/work/outputs retail-forecasting \
#           python run_all.py --config configs/full.yaml --lagllama-python /opt/venv-lagllama/bin/python
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common git curl ca-certificates build-essential libgomp1 && \
    add-apt-repository ppa:deadsnakes/ppa && apt-get update && \
    apt-get install -y --no-install-recommends python3.11 python3.11-venv python3.11-dev python3.10 python3.10-venv python3.10-dev && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY requirements.txt requirements-lagllama.txt ./
RUN python3.11 -m venv /opt/venv-main && /opt/venv-main/bin/pip install --upgrade pip && \
    /opt/venv-main/bin/pip install -r requirements.txt
RUN python3.10 -m venv /opt/venv-lagllama && /opt/venv-lagllama/bin/pip install --upgrade pip && \
    /opt/venv-lagllama/bin/pip install -r requirements-lagllama.txt
COPY . .
ARG LAGLLAMA_COMMIT=main
RUN git clone https://github.com/time-series-foundation-models/lag-llama.git external/lag-llama && \
    git -C external/lag-llama checkout ${LAGLLAMA_COMMIT}
ENV PATH="/opt/venv-main/bin:${PATH}"
CMD ["python", "run_all.py", "--config", "configs/smoke_test.yaml", "--lagllama-python", "/opt/venv-lagllama/bin/python"]
