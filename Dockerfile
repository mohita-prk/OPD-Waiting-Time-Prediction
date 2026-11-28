FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
COPY requirements ./requirements
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY src ./src
COPY params.yaml ./params.yaml
COPY mlflow.db ./mlflow.db
COPY models ./models
COPY mlruns ./mlruns

ENV PYTHONPATH=/app/src

EXPOSE 8000

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
