# PySpark ML Library explained

## ML Pipeline Example

```python
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import HashingTF, Tokenizer

# Configure an ML pipeline of three stages: tokenizer, hashingTF, and lr
tokenizer = Tokenizer(inputCol="text", outputCol="words")
hashingTF = HashingTF(inputCol=tokenizer.getOutputCol(), outputCol="features") # look at the method `getOutputCol`
lr = LogisticRegression(maxIter=10, regParam=0.001)
pipeline = Pipeline(stages=[tokenizer, hashingTF, lr])

# Fit the pipeline to training documents
model = pipeline.fit(training)
```

## spark.ml.feature

- `StringIndexer` - Converts categorical labels into numerical ones, so string columns can be fed to algorithms that only accept numbers.
- `Word2Vec` - An **Estimator** that takes sequences of words and trains a `Word2VecModel` mapping each word to a fixed-size vector.
- `PCA` - Principal Component Analysis — projects high-dimensional data into fewer dimensions while preserving as much variance as possible.
- `ChiSqSelector` - Keeps the most relevant features, ranked by the chi-square (χ²) test of association with the target.
- `Approximate Nearest Neighbor Search ` - Hashes data points so that similar points are more likely to land in the same bucket, making neighbour lookups cheap at scale. ( from pyspark.ml.feature import BucketedRandomProjectionLSHModel )

## Classification and Regression

- **Regression** -  `spark.ml.regression`
- **Classification** - `spark.ml.classification`

## Clustering

- Use: `spark.ml.clustering`
- KMeans - Partitions the data into K clusters by feature similarity. The default choice for customer segmentation and pattern recognition.
  - BisectingKMeans - Repeatedly splits clusters to build a tree of clusters, which makes the grouping easier to interpret and to cut at any depth.

## Collaborative Filtering

- Use: `spark.ml.recommendation`

```python
from pyspark.ml.recommendation import ALS

# Build the recommendation model using ALS on the training data
als = ALS(maxIter=5, regParam=0.01, userCol="userId",
          itemCol="movieId", ratingCol="rating")
model = als.fit(training)

# Generate top 10 movie recommendations for each user
userRecs = model.recommendForAllUsers(10)

# Generate top 10 user recommendations for a specified set of movies
movies = ratings.select(als.getItemCol()).distinct().limit(3)
movieSubSetRecs = model.recommendForItemSubset(movies, 10)
```

## Frequent Pattern Mining

- Use: `spark.ml.fpm`
- **Purpose**: identify recurring patterns, associations and correlations in large datasets. The two algorithms differ in one thing: whether the order of items matters.
- **FP-Growth** -  which items customers frequently buy together in one basket.
- **PrefixSpan** - purchasing behaviour over time, where what came first changes the meaning.

Example: 

```python
from pyspark.ml.fpm import FPGrowth

df = spark.createDataFrame([
    (0, [1, 2, 5]), (1, [1, 2, 3, 5]), (2, [1, 2])], ["id", "items"])

fpGrowth = FPGrowth(itemsCol="items", minSupport=0.5, minConfidence=0.6)
model = fpGrowth.fit(df)

# Display frequent itemsets
model.freqItemsets.show()

# transform examines the input items against all association rules
# and summarizes the consequents as prediction
model.transform(df).show()
```


## ML Tuning

- spark.ml.evaluation
- spark.ml.tuning

- `TrainValidationSplit` - Evaluates each parameter combination against one train/validation split. Much cheaper than k-fold, but a noisier estimate.
- `CrossValidator` - Splits the data into k folds, holds each out in turn, and averages the k scores. The most reliable estimate — and k× the training cost.

## Transformers

# Reproducible train / validation / test split with a fixed seed

```python
train_df, validation_df, test_df = df.randomSplit([0.6, 0.2, 0.2], seed=42)
print("Training Data:");   train_df.show()
print("Validation Data:"); validation_df.show()
print("Testing Data:");    test_df.show()
```

## Model Training Scenario: LogisticRegression

```python
from pyspark.sql import SparkSession
from pyspark.ml.classification import LogisticRegression

# Split the data into train and test sets
train_df, test_df = df_assembled.randomSplit([0.8, 0.2], seed=42)

# Initialize and fit Logistic Regression with specific hyperparameters
lr = LogisticRegression(featuresCol="features", labelCol="Adopted",
                        maxIter=10, regParam=0.01, threshold=0.3)
lr_model = lr.fit(train_df)

# Explain the parameters of the model
print(lr_model.explainParams())

# Make predictions on the test data
predictions = lr_model.transform(test_df)
predictions.select("AnimalID", "prediction", "probability").show()
```

## Creating and Fitting a Pipeline in Spark ML

```python
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression

# Define the stages
assembler = VectorAssembler(inputCols=["Age", "Weight", "BreedIndex"],
                            outputCol="features")
scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures")
lr = LogisticRegression(featuresCol="scaledFeatures", labelCol="Adopted")

# Chain the stages into one Pipeline and fit it
pipeline = Pipeline(stages=[assembler, scaler, lr])
pipeline_model = pipeline.fit(train_df)

# Save and reload the fitted Pipeline
pipeline_model.save("/path/to/pipeline_model")
loaded_pipeline_model = PipelineModel.load("/path/to/pipeline_model")
```

## Evaluating the Model Using the Spark ML API

```python
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# Assuming predictions have been made on the test dataset
predictions = lr_model.transform(test_df)

# Evaluate on area under the ROC curve
evaluator = BinaryClassificationEvaluator(labelCol="Adopted",
    rawPredictionCol="rawPrediction", metricName="areaUnderROC")
roc_auc = evaluator.evaluate(predictions)

print(f"Area Under ROC: {roc_auc:.2f}")
```

## MLflow Models

```python
# Load as a Spark UDF
import mlflow
from pyspark.sql.functions import struct, col
logged_model = 'runs:/<run-id>/model'

# Load the model as a Spark UDF
loaded_model = mlflow.pyfunc.spark_udf(spark, model_uri=logged_model, result_type='double')

# Predict on a Spark DataFrame
df.withColumn('predictions', loaded_model(struct(*map(col, df.columns))))
```

```python
# Load as a PyFunc model
import mlflow
import pandas as pd
logged_model = 'runs:/<run-id>/model'

# Load the model as a PyFuncModel
loaded_model = mlflow.pyfunc.load_model(logged_model)

# Predict on a pandas DataFrame
loaded_model.predict(pd.DataFrame(data))
```