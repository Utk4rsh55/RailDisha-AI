# Stage 1: Build React frontend into /build/dist
FROM node:22-slim AS frontend
WORKDIR /build
COPY package.json package-lock.json index.html vite.config.js ./
COPY src/ ./src/
COPY public/ ./public/
RUN npm ci && npm run build

# Stage 2: Python ML/Analytics runtime + Uvicorn ASGI server
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# LightGBM requires OpenMP runtime (libgomp1)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py pyproject.toml ./
COPY raildisha/ ./raildisha/
COPY artifacts/ ./artifacts/
COPY data/raildisha.db ./data/raildisha.db
COPY data/kaggle_delays.parquet ./data/kaggle_delays.parquet
COPY --from=frontend /build/dist ./dist/

EXPOSE 5173

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-5173} --workers 1"]
