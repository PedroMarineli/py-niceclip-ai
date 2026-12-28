FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

RUN groupadd -g 10001 niceclip && \
    useradd -u 10001 -g niceclip -m -s /bin/bash niceclip && \
    mkdir -p /app/data && \
    chown -R niceclip:niceclip /app

COPY --chown=niceclip:niceclip . .

USER niceclip
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "main.py"]

