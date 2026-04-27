# ---- Stage 1: build dependencies ----
# Pinned to 3.11-slim — do NOT change to 3.12+ without testing
# all deps first. torch wheels and sentence-transformers have
# been verified on 3.11. Render defaults to 3.14 which breaks
# older torch pinned versions — we lock here to be safe.
FROM python:3.11-slim AS builder

WORKDIR /build

# system deps for faiss and sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# install into a prefix we can copy later
RUN pip install --user --no-cache-dir -r requirements.txt


# ---- Stage 2: runtime image ----
FROM python:3.11-slim AS runtime

WORKDIR /app

# minimal runtime deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# copy installed packages from builder
COPY --from=builder /root/.local /root/.local

# non-root user — good practice
RUN useradd -m -u 1001 agentforge
RUN chown -R agentforge:agentforge /app

# copy source code
COPY --chown=agentforge:agentforge . .

# create data directory for FAISS index
RUN mkdir -p /app/data && chown agentforge:agentforge /app/data

USER agentforge

# make sure user-installed packages are on PATH
ENV PATH=/root/.local/bin:$PATH
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# default command — FastAPI backend
# override in docker-compose for the UI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

EXPOSE 8000
EXPOSE 8501
