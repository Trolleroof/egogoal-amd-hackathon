FROM node:22-bookworm-slim

WORKDIR /app

ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=egl \
    PYTHON_BIN=/opt/venv/bin/python

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libegl1 \
        libgl1 \
        libglib2.0-0 \
        libosmesa6 \
        python3 \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY package*.json ./
RUN npm ci --include=dev

COPY requirements.txt ./
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && sed '/^torch$/d' requirements.txt > /tmp/requirements-docker.txt \
    && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements-docker.txt opencv-python-headless

COPY . .

RUN npm run build \
    && npm prune --omit=dev

EXPOSE 3000

CMD ["npm", "start"]
