FROM python:3.11-slim

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Match the CPU scientific stack used by the shared worker, not upstream's
# older Python 3.9 lockfile. No GPU runtime or model weights are installed.
RUN python -m pip install --no-cache-dir --index-url "$PIP_INDEX_URL" \
    numpy==2.3.5 scipy==1.17.1 matplotlib==3.11.2 \
    pandas==3.1.2 mne==1.13.2 ipykernel==7.4.0 pillow==13.0.0 \
    && mkdir -p /input /workspace

WORKDIR /workspace
