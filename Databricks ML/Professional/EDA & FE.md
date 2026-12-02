## Exploratory Data Analysis


Business Requirements

1. Low pH >= Q1 ( 25% )
2. Avg pH: < Q1 and < Q3
3. High pH: >= Q3

```python
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

df = DataFrame([])

features = [
    'fixed_acidity',
    'volantile_acidity',
    'citric_acid',
    'pH',
    'sulphates',
    'alcohol',
    'quality',
]
target = ['quality']
_pk = ['wine_id']

# Step 1. Create DF with features and primary key

feature_df = df.select(_pk + features)

# Step 2. Feature Engineering ( apply business logic ) 

quantiles = feature_df.approxQuantile('pH', [0.25, 0.75], 0.0)
Q1, Q3 = quantiles

feature_df2 = feature_df.withColumn(
    'pH Category',
    F.when(F.col('pH') <= Q1, 'Low')
    .when(F.col('pH').between(Q1, Q3), 'Average')
    .otherwise('High')
)

# Step 3. Save Features to a Feature table

from databricks.feature_engineering import FeatureEngineeringClient

fe_cli = FeatureEngineeringClient()

feat_table_name = 'catalog.schema.feature_table'

fe.create_table(
    name = feat_table_name,
    primary_keys = _pk,
    df = feature_df2,
    description = 'Wine Quality Features',
    tags = {"source": "bronze", "format": "delta"}
)

# Step 4. Check - Go to Calalog tab -> calog_name -> schema_name -> FeatureTableName -> Exists as Delta table

```

<hr />

## Genie Code for ML EDA

A good Genie Code prompt for EDA includes the following:
1. The DataFrame to use (e.g., telco_df)
2. The target variable (e.g., Churn)
3. The analyses to run (class balance, missing values, feature-vs-target comparisons)
4. The libraries to use (matplotlib / seaborn)

Example prompt:

```text
Using the Spark DataFrame `telco_df`, convert it to pandas and perform EDA as follows:
1. Plot a bar chart showing the count and percentage of each class in the `Churn` column.
2. Plot a horizontal bar chart showing the percentage of missing values for each column.
3. Use matplotlib for all visualizations. 
4. Add clear titles, axis labels, and display value annotations where helpful.
5. Briefly describe any insights from the plots in comments.
```


## The two most common file-ingestion patterns look like this

```python
# Auto Loader: incrementally ingest new CSV files from a volume into a bronze table
(spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("cloudFiles.schemaLocation", checkpoint_path)
    .load(source_volume_path)
  .writeStream
    .option("checkpointLocation", checkpoint_path)
    .trigger(availableNow=True)
    .toTable("telco_bronze"))

-- COPY INTO: idempotent batch load with SQL
COPY INTO telco_bronze
FROM '/Volumes/catalog/schema/raw/telco/'
FILEFORMAT = CSV
FORMAT_OPTIONS ('header' = 'true', 'inferSchema' = 'true')
```

Common treatments

| Treatment	| What it does | Trade-off |
| --- |--- |--- |
| Remove	| Drop rows that contain invalid values	Simple, but loses data. | Use it for clear errors |
| Cap (winsorize)	| Clip values to a percentile range, such as the 1st to 99th |	Keeps every row while limiting the influence of extremes |
| Transform	 | Apply a log or square-root transform to compress a long tail	| Changes how the feature is interpreted |
| Use robust methods	| Choose KNN, RobustScaler or median imputation instead of mean-based methods	| Reduces sensitivity without changing the data |
| Flag	| Add an indicator column such as is_outlier	| Lets the model learn whether extreme values matter |



## Data Sampling

### Random Sampling
```python
# Random sample: keep about 5% of the rows
random_sample = df.sample(withReplacement=False, fraction=0.05, seed=42)
print(f"Random sample: {random_sample.count():,} rows")
```

### Stratified Sampling
```python
# Keep about 10% of each class; fractions are per class and approximate
stratified_sample = df.sampleBy("label", fractions={0: 0.1, 1: 0.1}, seed=42)
display(stratified_sample.groupBy("label").count())
```

### Cluster Sampling 

```python
# Pick about 20% of the stores, then keep every row from those stores
chosen_stores = df.select("store_id").distinct().sample(fraction=0.2, seed=42)
cluster_sample = df.join(chosen_stores, on="store_id")

# Split the distinct customers, not the rows, so a customer never appears in both sets
train_ids, test_ids = df.select("customer_id").distinct().randomSplit([0.8, 0.2], seed=42)
train_df = df.join(train_ids, "customer_id")
test_df = df.join(test_ids, "customer_id")
```

## Feature Engineering ( aka Feature Store in Unity Catalog )

Feature Engineering in Unity Catalog provides an end-to-end platform for defining, storing, and serving features.

It has two core capabilities — Featurization and Feature Tables — and supports three downstream workflows:
- training dataset creation
- batch scoring,
- online serving.