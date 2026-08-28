# ── Base image ────────────────────────────────────────────────────
FROM python:3.10-slim

# ── Set working directory ─────────────────────────────────────────
WORKDIR /app

# ── Install system dependencies ───────────────────────────────────
RUN apt-get update && apt-get install -y \
 gcc \
 g++ \
 && rm -rf /var/lib/apt/lists/*

# ── Copy requirements first (layer caching) ───────────────────────
COPY requirements.txt .

# ── Install Python dependencies ───────────────────────────────────
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application code ─────────────────────────────────────────
COPY app.py .

# ── Copy saved models ─────────────────────────────────────────────
COPY models/ ./models/

# ── Expose port ───────────────────────────────────────────────────
EXPOSE 8000

# ── Start FastAPI ─────────────────────────────────────────────────
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]