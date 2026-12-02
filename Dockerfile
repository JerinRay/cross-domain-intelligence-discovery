# Cross-Domain Intelligence dashboard (and pipeline) in one image.
#
#   docker build -t cross-domain-intelligence .
#   docker run -p 8501:8501 cross-domain-intelligence                       # demo snapshot (demo/)
#   docker compose up                                                         # with your own data folders
#
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    PORT=8501

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

# spaCy model for the NLP stage of the pipeline (the dashboard does not need it).
ARG INSTALL_SPACY_MODEL=1
RUN if [ "$INSTALL_SPACY_MODEL" = "1" ]; then python -m spacy download xx_ent_wiki_sm || echo "spaCy model skipped"; fi

COPY src ./src
COPY frontend ./frontend
COPY scripts ./scripts
COPY .streamlit ./.streamlit
COPY demo ./demo

# Run as a normal user; the data folders stay writable for uploads and pipeline runs.
RUN useradd --create-home appuser \
    && mkdir -p logs datasets/raw datasets/processed knowledge_base \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\", \"8501\")}/_stcore/health', timeout=4)"

# PORT is set by hosts such as Render or Railway; 8501 locally.
CMD ["sh", "-c", "streamlit run frontend/app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
