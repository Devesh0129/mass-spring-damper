# Small official Python image
FROM python:3.13-slim

# Matplotlib needs a writable config folder, also when run as a non-root user
ENV MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first, so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY simulate.py .

# Input and output live in a folder mounted from the host at /data
ENTRYPOINT ["python", "simulate.py"]
CMD ["--input", "/data/input.json", "--output-dir", "/data/out"]
