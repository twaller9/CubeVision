# CubeVision backend: FastAPI + WebSockets + the three vision models on CPU (no GPU needed).
# The model weights are NOT in the repo: mount det.pt, pose.pt and colour.pt at /models.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    CUBEVISION_NO_DOTENV=1 \
    CUBEVISION_MODELS=/models \
    CUBEVISION_DATA=/data \
    CUBEVISION_DIAG_DIR=/data/diagnostics
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-vision.txt ./
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt -r requirements-vision.txt scipy
COPY cubevision ./cubevision
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/diag', timeout=3)"
CMD ["uvicorn", "cubevision.server:app", "--host", "0.0.0.0", "--port", "8000"]
