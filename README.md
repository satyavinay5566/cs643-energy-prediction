# CS 643 Programming Assignment 2: Energy Consumption Prediction

Spark MLlib model that predicts the energy consumption of a building. The model is trained in parallel on an AWS EMR cluster and the prediction app runs on one EC2 instance, with or without Docker.

Docker image: https://hub.docker.com/r/vinay9669/cs643-energy-prediction

## Files

* `train.py` trains the model on the EMR cluster. It tries linear regression (a few regParam values) and random forest, compares them on the validation set and saves the one with the lowest RMSE.
* `predict.py` loads the model from the `model` folder, reads the test file given on the command line and prints the RMSE.
* `model/` is the trained model (linear regression, validation RMSE 0.0137).
* `Dockerfile` builds the prediction image with the model inside.

## Training on EMR

```bash
aws s3 cp TrainingDataset.csv s3://<bucket>/data/
aws s3 cp ValidationDataset.csv s3://<bucket>/data/
aws s3 cp train.py s3://<bucket>/code/
```

Then create an EMR cluster (emr-7.14.0, Spark, 1 primary and 4 core m5.xlarge nodes) with this step:

```bash
spark-submit --deploy-mode client --conf spark.dynamicAllocation.enabled=false \
  --num-executors 4 --executor-cores 2 \
  s3://<bucket>/code/train.py s3://<bucket>/data/TrainingDataset.csv \
  s3://<bucket>/data/ValidationDataset.csv s3://<bucket>/model
```

## Prediction without Docker (Ubuntu 24.04)

```bash
sudo apt-get install -y openjdk-17-jre-headless python3-venv
python3 -m venv ~/venv
~/venv/bin/pip install pyspark==3.5.8 numpy setuptools
cd cs643-energy-prediction
~/venv/bin/python predict.py /path/to/TestDataset.csv
```

## Prediction with Docker

```bash
docker run -v /path/to/folder:/data vinay9669/cs643-energy-prediction /data/TestDataset.csv
```

The folder with the test file is mounted at `/data` inside the container. The output is the RMSE, for example:

```
RMSE: 0.0137
```
