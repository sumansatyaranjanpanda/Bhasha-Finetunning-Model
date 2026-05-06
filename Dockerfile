# Inference-only Dockerfile (training runs on host with GPU/RAM access).
# Build:  docker build -t bhasha:latest .
# Run:    docker run -p 8080:8080 -v $(pwd)/outputs:/app/outputs bhasha:latest

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8080

WORKDIR /app

# System deps for llama-cpp-python
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git curl && \
    rm -rf /var/lib/apt/lists/*

# Install Python deps. Skip torch/peft/bitsandbytes — not needed for GGUF inference.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir \
        fastapi==0.115.0 \
        uvicorn[standard]==0.29.0 \
        pydantic-settings==2.0.0 \
        structlog==25.0.0 \
        python-dotenv==1.0.1 \
        llama-cpp-python==0.2.62 \
        rapidfuzz==3.6.2 \
        redis==5.0.3

COPY src/        /app/src/
COPY static/     /app/static/
COPY .env.example /app/.env.example

# Mount outputs/ as a volume at runtime — model files are too big for the image.

EXPOSE 8080
CMD ["uvicorn", "src.inference.server:app", "--host", "0.0.0.0", "--port", "8080"]
