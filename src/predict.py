import sys
import os

from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator

if len(sys.argv) != 2:
    print("Usage: python predict.py <dataset.csv>")
    sys.exit(1)

dataset_path = os.path.abspath(sys.argv[1])

base_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

model_path = os.path.join(
    base_path, "models", "best_model"
)

spark = SparkSession.builder \
    .appName("Energy Consumption Prediction") \
    .master("local[2]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

data = spark.read.csv(
    dataset_path,
    header=True,
    inferSchema=True
)

model = PipelineModel.load(model_path)

predictions = model.transform(data)

evaluator = RegressionEvaluator(
    labelCol="Energy Consumption",
    predictionCol="prediction",
    metricName="rmse"
)

rmse = evaluator.evaluate(predictions)

predictions.select(
    "Energy Consumption",
    "prediction"
).show(10, truncate=False)

print("Total Records:", data.count())
print("RMSE:", rmse)

spark.stop()
