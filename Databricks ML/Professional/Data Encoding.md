## Categorical Features on Databricks

| Type	| Example |	Starting point on Databricks |
| --- | --- | --- |
| Nominal	| City, PaymentMethod (no order) |	StringIndexer → OneHotEncoder |
| Ordinal	| Small < Medium < Large	| An explicit mapping you define (section C) |
| Binary	| Yes / No	| A 0/1 column, or the same one-hot pipeline |
| High-cardinality	| Product ID, ZIP code	| Group rare values into "Other"; consider advanced encodings |


## EDA for categorical features

```python
from pyspark.sql import functions as F

# String columns are the candidates for encoding (exclude IDs and the target)
category_cols = [f.name for f in telco_df.schema.fields
                 if f.dataType.simpleString() == "string" and f.name not in ("customerID", "Churn")]

# How many distinct values does each one have?
display(telco_df.select([F.approx_count_distinct(c).alias(c) for c in category_cols]))
```

## Three Categorical-Feature Challenges

| The challenge | The issue                                                                                                   | The solution                                                                                                               |
|----------------|-------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------|
| High cardinality | Many unique values in a categorical feature can lead to increased dimensionality and potential overfitting.| 	Group rare categories into "Other", keep the top N plus "Other", or use an advanced encoding (target encoding, embeddings) |
| Missing values	| Categorical features often have missing values, which need to be addressed before model training| Treat missing as its own category ("Unknown", or StringIndexer(handleInvalid="keep")), or impute the mode or a constant |
| String types | 	Spark ML estimators read a numeric feature vector, so string categories must be encoded first.| One-hot encoding, label encoding, target encoding, embeddings                                                           |


## One-Hot Encoding with Spark ML

```python
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler

category_cols = ["gender", "Contract", "PaymentMethod"]
index_cols = [f"{c}_idx" for c in category_cols]
ohe_cols = [f"{c}_ohe" for c in category_cols]

pipeline = Pipeline(stages=[
    StringIndexer(inputCols=category_cols, outputCols=index_cols, handleInvalid="keep"), #  assigns null values and categories that were not seen during training to one extra index.
    OneHotEncoder(inputCols=index_cols, outputCols=ohe_cols),       # dropLast=True by default
    VectorAssembler(inputCols=ohe_cols, outputCol="categorical_features"), # collect all one-hot columns into a single vector column for ML
])

pipeline_model = pipeline.fit(train_df)          # category lists are learned from training data only
test_encoded = pipeline_model.transform(test_df) # transform test data using the learned category lists

# A value that never appeared in training still gets an index instead of an error
new_df = spark.createDataFrame([("Female", "Month-to-month", "Crypto wallet")], category_cols)
display(pipeline_model.transform(new_df).select("PaymentMethod", "PaymentMethod_idx", "PaymentMethod_ohe"))
```

## Warning !
Ordinal encoding is not handled by StringIndexer.
If your categories have a true order (e.g., Freshman < Sophomore < Junior < Senior), do not use StringIndexer—it assigns indices by frequency, not order. You must map ordered categories manually (e.g., with when().otherwise() or a mapping DataFrame). Using StringIndexer here can mislead your model and invalidate results.

```python
contract_ord = (
    F.when(F.col("Contract") == "Month-to-month", 1)
     .when(F.col("Contract") == "One year", 2)
     .when(F.col("Contract") == "Two year", 3)
)
telco_df = telco_df.withColumn("Contract_ord", contract_ord)
```

## Target Encoding (Advanced)

Description: `Target encoding replaces each category with the mean of the target variable for all rows belonging to that category.

| City     | Clicked |
| -------- | ------- |
| New York | 1       |
| New York | 0       | 
| Paris    | 0       |
| Paris    | 1       |
| London   | 1       |

| City     | Clicked | City_encoded |
| -------- | ------- | ------------ |
| New York | 1       | 0.5          |
| New York | 0       | 0.5          |
| Paris    | 0       | 0.5          |
| Paris    | 1       | 0.5          |
| London   | 1       | 1.0          |

| City | Target (Clicked) | Mean | 
|------|------------------|------|
| New York | [1, 0] | 0.5 |
| Paris | [0, 1] | 0.5 |
| London | [1] | 1.0 |

## Warning 

Target leakage is a critical risk with target encoding.
Never compute category means using the full dataset (including validation or test data)—this leaks future information into your training features and invalidates model evaluation.
Always compute means on the training set only, then apply those means to validation and test sets. For categories not seen during training, use the global training-set target mean as a fallback.


Implementation on PySpark ( available since **Apache Spark 4.0** ).

```python
from pyspark.ml.feature import StringIndexer, TargetEncoder
 
indexer = StringIndexer(inputCol="PaymentMethod", outputCol="PaymentMethod_idx")
encoder = TargetEncoder(inputCol="PaymentMethod_idx", outputCol="PaymentMethod_te",
                        labelCol="label", targetType="binary", smoothing=1.0, handleInvalid="keep")
# Fit both stages on train_df only, then transform train_df and test_df
```

## Optional: Embeddings

Embeddings are most useful for very high-cardinality features or for text, images, and other unstructured data. For typical tabular categories, start with the Spark ML pipeline in section B.

Example of Embeddings Table 

| Item	| One-Hot Vector	| Embedding Vector	| Note |
| ------ | --------------- | ---------------- | ----- |
| TV	| [1, 0, 0, 0]	| [0.5, 1.2, -0.8]	| 
| Laptop	| [0, 1, 0, 0]	| [0.6, 1.1, -0.7]	| Close to TV in embedding space |
| Book	| [0, 0, 1, 0]	| [0.2, -0.4, 1.5]	|
| Mug	| [0, 0, 0, 1]	| [0.7, -0.5, 0.4]	|
| Dimensions	| 4 — one per category	| 3 — fixed regardless of catalog size	| Embeddings scale better with cardinality |


## How Embeddings Are Produced

Embeddings can be sourced in three ways. Once produced, they are typically persisted as features, indexed for similarity search, and served in real time.

| Source |	Examples |
| --- | --- |
| Learned during training	| Neural network embedding layers — common for recommendation systems and deep tabular models | 
| Pretrained models	| Word2Vec, FastText, sentence transformers, image encoders — pre-computed on large corpora| 
| Foundation model APIs	| Embedding endpoints on Databricks Model Serving| 


## Use Cases for Embeddings vs One-Hot Encoding

The table below compares the two approaches across key properties to help you choose the right encoding for your use case.

| Property |	One-Hot Encoding |	Embeddings |
| --- | --- | --- |
| Representation	| Sparse binary vectors (high-dimensional) |	Dense numeric vectors (low-dimensional) |
| Captures semantics?	| No	| Can — items that behave similarly in the training task tend to end up close together |
| Scales with cardinality	| Poorly	| Well |
| Best for	| Simple models, low-cardinality features	| Neural networks, large vocabularies, recommender systems |