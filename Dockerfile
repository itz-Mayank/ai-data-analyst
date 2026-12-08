# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LOG_DIR=/tmp/logs

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY analyst ./analyst
COPY app ./app
COPY data/samples ./data/samples
COPY evals ./evals
COPY .streamlit ./.streamlit

RUN useradd --create-home --uid 1000 analyst && chown -R analyst /app
USER analyst

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
