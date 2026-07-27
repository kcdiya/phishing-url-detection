# Containerised deployment of the Phishing URL Detection API
# (Sec "Manage system deployment and integration" of the project specification)
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY api/ api/
COPY config/ config/
COPY saved_models/ saved_models/
COPY data/processed/vocab.json data/processed/vocab.json

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
