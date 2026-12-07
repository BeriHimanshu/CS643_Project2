# CS643 - Cloud Computing Project 2

## Energy Consumption Prediction Using Apache Spark

## Introduction

The main objective of this project is to predict building energy
consumption using machine learning and distributed computing.
Python and Apache Spark MLlib are used to train different
regression models on four AWS EC2 instances.

After training, the model with the lowest RMSE is saved and used
for prediction. The prediction application is also containerized
using Docker so that it can run independently of the Spark cluster.

## Technologies Used

- Python 3.12
- Apache Spark 3.5.3
- PySpark MLlib
- NumPy
- Java 17
- Ubuntu 24.04 LTS
- AWS EC2
- Docker
- GitHub
- Docker Hub

Java is only used as a runtime dependency for Apache Spark.
The training and prediction applications are written in Python.

## AWS Setup

Four t3.medium EC2 instances were created in the us-east-1
AWS region.

One instance was configured as the Spark master and also
operates as a worker. The other three instances were
configured as Spark workers.

The cluster has seven configured worker cores and seven GiB
of configured worker memory.

NFS was configured to share the model directory between
the four instances.

## Dataset

Two datasets were used in this project:

- TrainingDataset.csv: 800 records
- ValidationDataset.csv: 200 records

The dataset contains the following features:

- Building Type
- Square Footage
- Number of Occupants
- Appliances Used
- Average Temperature
- Day of Week

The target variable is Energy Consumption.

The original datasets are not included in this repository.

## Data Preprocessing

StringIndexer and OneHotEncoder were used to convert
categorical features into numerical values.

VectorAssembler was used to combine the input features
into a single feature vector for model training.

## Model Training

Three machine learning algorithms were used:

1. Linear Regression
2. Random Forest Regression
3. Gradient Boosted Tree Regression

Each model was trained using the training dataset and
evaluated using the validation dataset.

RMSE was used to compare the performance of the models.

## Model Performance

| Model | Validation RMSE |
| --- | ---: |
| Linear Regression | 0.013731134228076723 |
| Random Forest | 260.83523747750735 |
| Gradient Boosted Trees | 206.86617459420268 |

Linear Regression performed better than the other two
models and was selected as the final prediction model.

The trained model was saved using Spark PipelineModel.

## Project Structure

    CS643_Project2/
    ├── src/
    │   ├── train.py
    │   └── predict.py
    ├── models/
    │   └── best_model/
    ├── Dockerfile
    ├── requirements.txt
    ├── .dockerignore
    ├── .gitignore
    └── README.md

## Distributed Training

Before running the training application, the Spark cluster
and NFS shared model directory must be configured.

Both datasets should be placed inside the data directory
at the same absolute path on all four EC2 instances.

The following command was used to train the models on
the distributed Spark cluster:

```bash
~/spark/bin/spark-submit \
    --master spark://172.31.27.38:7077 \
    --deploy-mode client \
    --driver-memory 768m \
    --executor-memory 1g \
    --executor-cores 1 \
    --total-executor-cores 7 \
    --conf spark.sql.shuffle.partitions=28 \
    --conf spark.sql.adaptive.enabled=false \
    --conf spark.cores.max=7 \
    --conf spark.pyspark.python=/home/ubuntu/spark-env/bin/python \
    --conf spark.pyspark.driver.python=/home/ubuntu/spark-env/bin/python \
    src/train.py
```

The master IP address and environment paths should be
updated according to the AWS environment being used.

## Prediction Without Docker

Java 17 and the required Python libraries must be installed
before running the prediction application.

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Run the prediction application:

```bash
python src/predict.py data/ValidationDataset.csv
```

The application takes the dataset path as a command-line
argument, loads the saved model and calculates RMSE using
Spark MLlib.

## Building the Docker Image

The Docker image contains the prediction application,
trained model and required dependencies.

```bash
docker build -t energy-prediction:latest .
```

## Docker Hub Repository

The Docker image is available at:

https://hub.docker.com/r/himanshuhimanshu123/cs643-energy-prediction

The image can be downloaded using:

```bash
docker pull himanshuhimanshu123/cs643-energy-prediction:latest
```

## Prediction With Docker

The following command runs the prediction application
inside the Docker container:

```bash
docker run --rm \
    --network none \
    --hostname energy-prediction \
    --add-host energy-prediction:127.0.0.1 \
    -v "$PWD/data:/data:ro" \
    himanshuhimanshu123/cs643-energy-prediction:latest \
    /data/ValidationDataset.csv
```

To evaluate another dataset, replace ValidationDataset.csv
with the required CSV filename, such as TestDataset.csv.

The input dataset must contain the same required columns,
including Energy Consumption for RMSE calculation.

The Docker application runs independently of the Spark
cluster and does not require internet access for prediction.

## Final Results

| Execution Method | RMSE |
| --- | ---: |
| Distributed Training Evaluation | 0.013731134228076723 |
| Prediction Without Docker | 0.013731134228076725 |
| Prediction With Docker | 0.013731134228076725 |

Total validation records: 200

Docker execution exit status: 0

## Conclusion

Through this project, I gained practical experience with
distributed machine learning, AWS EC2, Apache Spark and
Docker. Linear Regression provided the lowest RMSE among
the three models.

The prediction application produced consistent results
with and without Docker. Docker also made it possible
to run the prediction application independently of
the distributed Spark cluster.

## AI Assistance

AI assistance was used for coding guidance  and troubleshooting technical issues during development.
I carried out the AWS setup, code generation , command execution, testing and deployment.

## Author

Himanshu Himanshu

Master of Science in Data Science

New Jersey Institute of Technology
