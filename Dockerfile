FROM python:3.12-slim-bookworm

WORKDIR /app

RUN apt-get update && \
    apt-get install -y openjdk-17-jre-headless procps && \
    rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PYSPARK_PYTHON=python3
ENV SPARK_LOCAL_IP=127.0.0.1

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY src/predict.py src/predict.py
COPY models/best_model models/best_model

ENTRYPOINT ["python", "src/predict.py"]
