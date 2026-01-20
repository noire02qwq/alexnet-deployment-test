#!/bin/bash
# Start Triton Inference Server using Docker
# Mounts the local triton_model_repository to /models in the container

MODEL_REPO=$(pwd)/triton_model_repository

echo "Starting Triton Server..."
echo "Model Repository: $MODEL_REPO"

docker run --gpus=all --rm \
  -p8000:8000 -p8001:8001 -p8002:8002 \
  -v $MODEL_REPO:/models \
  nvcr.io/nvidia/tritonserver:23.10-py3 \
  tritonserver --model-repository=/models
