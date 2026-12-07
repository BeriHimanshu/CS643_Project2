
import os
import socket

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator

spark = SparkSession.builder \
    .appName("Energy Consumption Model Training") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

base_path = "/home/ubuntu/CS643_Project2"

training = spark.read.csv(
    base_path + "/data/TrainingDataset.csv",
    header=True,
    inferSchema=True
).repartition(28).cache()

validation = spark.read.csv(
    base_path + "/data/ValidationDataset.csv",
    header=True,
    inferSchema=True
).repartition(14).cache()

print("Training records:", training.count(), flush=True)
print("Validation records:", validation.count(), flush=True)

def partition_host(rows):
    count = sum(1 for row in rows)
    yield (socket.gethostname(), count)

hosts = training.rdd.mapPartitions(partition_host) \
    .reduceByKey(lambda a, b: a + b).collect()

print("Training data distribution:", flush=True)

for host, count in hosts:
    print(host, count, flush=True)

building_indexer = StringIndexer(
    inputCol="Building Type",
    outputCol="building_index",
    handleInvalid="keep"
)

day_indexer = StringIndexer(
    inputCol="Day of Week",
    outputCol="day_index",
    handleInvalid="keep"
)

encoder = OneHotEncoder(
    inputCols=["building_index", "day_index"],
    outputCols=["building_encoded", "day_encoded"]
)

assembler = VectorAssembler(
    inputCols=[
        "building_encoded",
        "Square Footage",
        "Number of Occupants",
        "Appliances Used",
        "Average Temperature",
        "day_encoded"
    ],
    outputCol="features"
)

label = "Energy Consumption"

models = {
    "Linear Regression": LinearRegression(
        featuresCol="features",
        labelCol=label,
        maxIter=100,
        regParam=0.0
    ),
    "Random Forest": RandomForestRegressor(
        featuresCol="features",
        labelCol=label,
        numTrees=100,
        maxDepth=6,
        seed=42
    ),
    "Gradient Boosted Trees": GBTRegressor(
        featuresCol="features",
        labelCol=label,
        maxIter=50,
        maxDepth=4,
        seed=42
    )
}

evaluator = RegressionEvaluator(
    labelCol=label,
    predictionCol="prediction",
    metricName="rmse"
)

best_model = None
best_name = None
best_rmse = float("inf")

for name, algorithm in models.items():

    print("\nTraining:", name, flush=True)

    pipeline = Pipeline(stages=[
        building_indexer,
        day_indexer,
        encoder,
        assembler,
        algorithm
    ])

    model = pipeline.fit(training)

    predictions = model.transform(validation)

    rmse = evaluator.evaluate(predictions)

    print(name, "RMSE:", rmse, flush=True)

    if rmse < best_rmse:
        best_rmse = rmse
        best_model = model
        best_name = name

model_path = os.path.join(base_path, "models", "best_model")

best_model.write().overwrite().save(model_path)

print("\nFINAL RESULTS", flush=True)
print("Best Model:", best_name, flush=True)
print("Best RMSE:", best_rmse, flush=True)
print("Model saved at:", model_path, flush=True)

training.unpersist()
validation.unpersist()

spark.stop()
