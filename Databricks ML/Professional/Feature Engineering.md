## Create a training dataset using `FeatureLookup`

The three objects in this workflow have different jobs:

- **Feature table** (`feature_table_name`): stores reusable feature values, with one row per entity (`wine_id`). The primary key lets Databricks find the right row later.
- **`FeatureLookup`** (`feature_lookup`): describes which feature table to read and how to match its rows to examples. Here, `wine_id` in the training examples matches `wine_id` in the feature table.
- **Training set** (`training_set_spec`): combines the example rows and their labels with the looked-up features. Calling `load_df()` performs that lookup and returns the dataframe used for model training.

`FeatureEngineeringClient` is the API used to create/manage feature tables and define training sets. It uses the feature-table metadata when constructing the training data.

```python
from databricks.feature_engineering import FeatureLookup, FeatureEngineeringClient

source_table_name = "catalog_name.schema_name.table_name"
feature_table_name = "catalog_name.schema_name.features"
primary_key = "wine_id"
label = "quality"  # The target value the model should learn to predict.

# Read the source data. It contains the entity key, input columns, and target label.
wine_df = spark.read.table(source_table_name)

# Do not treat either the entity key or the target label as a model feature.
feature_columns = [
    column
    for column in wine_df.columns
    if column not in (primary_key, label)
]

# Keep labels for the training examples. test_df is held out for evaluation.
train_df, test_df = wine_df.randomSplit([0.8, 0.2], seed=42)
training_examples = train_df.select(primary_key, label)

# Persist feature values separately from labels. This feature table contains
# one row per wine and only the input columns that the model may use.
feature_table_df = wine_df.select(primary_key, *feature_columns)

fe = FeatureEngineeringClient()
fe.create_table(
    name=feature_table_name,
    df=feature_table_df,
    primary_keys=[primary_key],
    description="Wine Quality Feature Table",
)

# Define the join: for each training example, retrieve these features from
# feature_table_name using wine_id as the matching key.
feature_lookup = FeatureLookup(
    table_name=feature_table_name,
    lookup_key=primary_key,
    feature_names=feature_columns,
)

# Describe how to assemble the training data. The label stays in the examples;
# the entity key is only needed for the lookup, so exclude it from the result.
training_set_spec = fe.create_training_set(
    df=training_examples,
    label=label,
    feature_lookups=[feature_lookup],
    exclude_columns=[primary_key],
)

# Materialize the examples, labels, and looked-up features into one dataframe.
training_df = training_set_spec.load_df()
```

The resulting `training_df` contains the selected feature columns and `quality`, but not `wine_id`. `test_df` is not used in this snippet; it can be prepared with the same lookup pattern when you build an evaluation dataset.

Create the feature table once before creating the training set. If you need to replace an existing table, do so intentionally rather than dropping it on every run.
