# CPU-only image for the Gradio research dashboard.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    PORT=7860

WORKDIR /app

# libglib/libgl keep matplotlib/Pillow happy on slim images.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# The trained checkpoint (outputs/runs/resnet18/best.pt) is included in the repo,
# so inference works without downloading the dataset. Sample images live in
# assets/samples/. Only training/evaluation needs `python -m src.download`.
EXPOSE 7860
CMD ["python", "app.py"]
