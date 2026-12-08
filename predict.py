"""Loads the trained model and prints the RMSE for a test file.

Usage: python predict.py <test csv>
"""
import sys

from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import SparkSession

MODEL_PATH = "model"
LABEL = "EnergyConsumption"

test_path = sys.argv[1]

spark = (SparkSession.builder.appName("EnergyConsumptionPrediction").master("local[*]")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

test = spark.read.csv(test_path, header=True, inferSchema=True)
test = test.toDF(*[c.replace(" ", "") for c in test.columns])

model = PipelineModel.load(MODEL_PATH)
predictions = model.transform(test)
rmse = RegressionEvaluator(labelCol=LABEL, metricName="rmse").evaluate(predictions)

print(f"RMSE: {rmse:.4f}")

spark.stop()
