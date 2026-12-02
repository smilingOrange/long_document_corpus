FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/.cache/huggingface \
    TORCH_HOME=/workspace/.cache/torch \
    TMPDIR=/workspace/.cache/tmp

WORKDIR /app

# build-essential and git are required to compile Vecalign's dp_core Cython extension
RUN DEBIAN_FRONTEND=noninteractive apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git && \
    curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
        -o /usr/local/bin/cloudflared && \
    chmod +x /usr/local/bin/cloudflared && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-build-isolation "git+https://github.com/thompsonb/vecalign.git"

COPY server.py start.sh ./
RUN chmod +x /app/start.sh && \
    mkdir -p /workspace/.cache/huggingface /workspace/.cache/torch /workspace/.cache/tmp /workspace/outputs

EXPOSE 8000

CMD ["/app/start.sh"]