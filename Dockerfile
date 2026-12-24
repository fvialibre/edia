FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HOME=/app/.cache/huggingface \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    NUMEXPR_NUM_THREADS=4

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 openssh-client rsync \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Pre-warm the Gradio Hub theme so pod startup works even if HF Hub is briefly unreachable
RUN python -c "import gradio as gr; gr.themes.Base.from_hub('guidoivetta/edia-theme')" || true

COPY ediatool.py auth.py html_constants.py prompts.py tool.cfg load_cvqa.py workshop_dashboard.py ./
COPY data ./data
COPY interfaces ./interfaces
COPY modules ./modules
COPY language ./language
COPY examples ./examples
COPY scripts ./scripts

RUN mkdir -p /app/logs /app/data/cvqa_full_dataset /app/data/dollar_street

EXPOSE 7860 7861

CMD ["python", "ediatool.py", "--port", "7860"]
