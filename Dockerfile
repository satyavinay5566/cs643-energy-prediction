FROM python:3.12-slim-bookworm

# Java 17 for Spark 3.5
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*

# same Spark version as the EMR cluster that trained the model
# setuptools provides distutils, which PySpark 3.5 needs on Python 3.12
RUN pip install --no-cache-dir pyspark==3.5.8 numpy setuptools

WORKDIR /app
COPY predict.py .
COPY model ./model

ENTRYPOINT ["python", "predict.py"]
