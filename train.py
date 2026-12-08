"""Trains the energy consumption model on the Spark cluster.

Usage: spark-submit train.py <training csv> <validation csv> <model output path>
"""
import sys

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.sql import SparkSession

CATEGORICAL = ["BuildingType", "DayofWeek"]
NUMERIC = ["SquareFootage", "NumberofOccupants", "AppliancesUsed", "AverageTemperature"]
LABEL = "EnergyConsumption"


def read_csv(spark, path):
    df = spark.read.csv(path, header=True, inferSchema=True)
    # remove spaces from column names, e.g. "Building Type" becomes "BuildingType"
    return df.toDF(*[c.replace(" ", "") for c in df.columns])


def build_pipeline(regressor):
    indexer = StringIndexer(inputCols=CATEGORICAL, outputCols=[c + "Index" for c in CATEGORICAL],
                            handleInvalid="keep")
    encoder = OneHotEncoder(inputCols=indexer.getOutputCols(), outputCols=[c + "Vec" for c in CATEGORICAL])
    assembler = VectorAssembler(inputCols=NUMERIC + encoder.getOutputCols(), outputCol="features")
    return Pipeline(stages=[indexer, encoder, assembler, regressor])


train_path, validation_path, model_path = sys.argv[1], sys.argv[2], sys.argv[3]

spark = SparkSession.builder.appName("EnergyConsumptionTraining").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# split the training data into 16 partitions so it is processed by the executors on all worker nodes
train = read_csv(spark, train_path).repartition(16).cache()
validation = read_csv(spark, validation_path).cache()

models = {
    "LinearRegression regParam=0.0": LinearRegression(labelCol=LABEL, regParam=0.0),
    "LinearRegression regParam=0.01": LinearRegression(labelCol=LABEL, regParam=0.01),
    "LinearRegression regParam=0.1": LinearRegression(labelCol=LABEL, regParam=0.1),
    "LinearRegression regParam=1.0": LinearRegression(labelCol=LABEL, regParam=1.0),
    "RandomForest numTrees=50 maxDepth=5": RandomForestRegressor(labelCol=LABEL, numTrees=50, maxDepth=5, seed=42),
    "RandomForest numTrees=100 maxDepth=10": RandomForestRegressor(labelCol=LABEL, numTrees=100, maxDepth=10, seed=42),
}

evaluator = RegressionEvaluator(labelCol=LABEL, metricName="rmse")
best_name, best_model, best_rmse = None, None, float("inf")

for name, regressor in models.items():
    model = build_pipeline(regressor).fit(train)
    rmse = evaluator.evaluate(model.transform(validation))
    print(f"{name}: validation RMSE = {rmse:.4f}")
    if rmse < best_rmse:
        best_name, best_model, best_rmse = name, model, rmse

print(f"Best model: {best_name}, validation RMSE = {best_rmse:.4f}")
best_model.write().overwrite().save(model_path)

spark.stop()
