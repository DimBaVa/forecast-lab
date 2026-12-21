FROM python:3.12.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 FORECAST_MODEL=ridge
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 150 --retries 5 --disable-pip-version-check --only-binary=:all: -r requirements.txt
COPY forecast_lab/ forecast_lab/
COPY eval/ eval/
COPY data/cpi_panel.csv data/
COPY artifacts/inflation-v2.json artifacts/registered-ridge.json artifacts/
USER 10001:10001
RUN python -m forecast_lab --models ridge --gate ridge
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "forecast_lab.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--no-use-colors"]
