# UNTESTED: this image has not been built or run yet. It mirrors the tested local commands (pip install, uvicorn).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    SUPPORTDESK_DISABLE_EMBEDDINGS=1 SUPPORTDESK_DISABLE_MLFLOW=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY corpus ./corpus
COPY config ./config
COPY reports ./reports
COPY data/eval ./data/eval

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "-m", "uvicorn", "supportdesk.api:app", "--host", "0.0.0.0", "--port", "8000"]
