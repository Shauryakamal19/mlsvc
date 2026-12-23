FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 MODEL_DIR=/app/artifacts
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && mlsvc-train
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u;u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "mlsvc.api:app", "--host", "0.0.0.0", "--port", "8000"]
