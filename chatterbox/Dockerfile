FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY . .

# CPU sürümü torch + paket kurulumu (pyproject.toml üzerinden)
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -e .

RUN pip install --no-cache-dir fastapi "uvicorn[standard]"

EXPOSE 8001

ENV VOICE_REFERENCE_PATH=/app/voice_reference.wav

CMD ["uvicorn", "server_streaming:app", "--host", "0.0.0.0", "--port", "8001"]

