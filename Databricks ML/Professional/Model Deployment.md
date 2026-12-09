## Deployment Strategies

1. Batch - High Throughput, High Latency 
2. Streaming - Moderate Throughput, Moderate Latency
3. Real-time - Low Throughput, Low Latency
4. Edge/Embedded - Low Throughput, Low Latency


## The MLflow Model ("Flavor")

- Each MLflow Model is a directory of files plus an MLmodel file.
- The MLmodel file can define multiple flavors the model can be viewed in.
- With flavors, MLflow deployment tools can understand the model.
- The MLmodel file can carry additional metadata — signature, input_example, and more.


## Built-in Model Flavors and pyfunc

- Serves as a default model interface for MLflow Python models.
- Any MLflow Python model is expected to be loadable as a Python function.
- Allows you to deploy models as Python functions.
- Includes all the information necessary to load and use a model.
- Common functions: `log_model, save_model, load_model, predict`.

### Example built-in model flavors: 

1. Python function
2. Spark MLlib
3. Scikit-learn
4. PyTorch
5. TensorFlow
6. LLM models: OpenAI, LangChain, HuggingFace
7. Custom flavors

## From Registry to Deployment Modes

Delta Lake ( Feature Store ) → Model Training → Model Flavor → Model Registry → Deploy Strategy

 Deploy Strategy:
- Batch -> Apache Spark -> mlflow.pyfunc.spark_udf
- Streaming -> Spark Structured Streaming
- Real-Time -> Databricks Model Serving
- Edge -> Docker / TFLite / ONNX


## Batch Processing

### Loading a Model with pyfunc and Predicting

```python
import mlflow
mlflow.set_registry_uri("databricks-uc")

# Load the registered model from Unity Catalog as a generic pyfunc model
model_uri = "models:/main.ml_models.churn_model@champion"
model = mlflow.pyfunc.load_model(model_uri)

# Score new data — returns a prediction per input row
predictions = model.predict(new_data_pdf)
```

### For large tables, wrap the same model as a Spark UDF so scoring runs in parallel across the cluster and writes straight back to Delta:

```python
# Distribute scoring across the cluster with a Spark UDF
predict_udf = mlflow.pyfunc.spark_udf(spark, model_uri)
scored_df = new_data_df.withColumn("prediction", predict_udf(*new_data_df.columns))
scored_df.write.mode("overwrite").saveAsTable("main.ml_models.churn_predictions")
```
### Batch Inference with score_batch

```python
from databricks.feature_engineering import FeatureEngineeringClient
fe = FeatureEngineeringClient()

# Inference_df needs only the primary keys — features are looked up automatically
predictions_df = fe.score_batch(
    model_uri="models:/main.ml_models.churn_model@champion",
    df=inference_df,
)
display(predictions_df)
```

## Optimization

1. Enable Predictive Optimization on Schema level `ALTER SCHEMA catlog_name.schema_name ENABLE PREDICTIVE OPTIMIZATION`
2. Create Inference Table
```sql
CREATE TABLE catalog_name.schema_name.batch_inference (
    customer_id STRING,
    Churn STRING,
    tenure DOUBLE,
    prediction STRING)
    CLUSTER BY (customer_id, tenure) 
)
```
3. Write prediction to according table `prediction_fe_df.write.mode('append').option('mergeSchema', True).saveAsTable('catalog_name.schema_name.batch_inference')`
4. Manually Optimize Table `ANALYZE TABLE batch_inference COMPUTE STATISTICS FOR ALL COLUMNS; OPTIMIZE batch_inference`


## Streaming Inference Workflow

```sql
-- Simple SQL syntax for streaming ingestion
CREATE STREAMING TABLE sales_orders_raw
COMMENT "The raw sales orders, ingested from cloud storage."
AS SELECT * FROM STREAM
  read_files('/databricks-datasets/retail-org/sales_orders/', format => 'json');

-- Data Quality Validation and Monitoring
CREATE OR REFRESH STREAMING TABLE sales_orders_clean (
  CONSTRAINT valid_account_open_dt -- Stage 1: Bronze table — drop invalid rows
    EXPECT (
      account_open_dt IS NOT NULL
      AND account_close_dt > account_open_dt
    )
    ON VIOLATION DROP ROW
)
COMMENT "Bronze table with valid account IDs"
AS
SELECT * FROM STREAM(sales_orders_raw);
```

### Streaming Inference as the Final Step

```python
import dlt
import mlflow
from pyspark.sql.functions import struct

# Load the registered model from Unity Catalog as a Spark UDF
mlflow.set_registry_uri("databricks-uc")
predict_udf = mlflow.pyfunc.spark_udf(
    spark, "models:/main.ml_models.churn_model@champion"
)

# Final pipeline step: score each record as it streams in
@dlt.table(name="churn_predictions")
def churn_predictions():
    features = dlt.read_stream("sales_orders_clean")
    return features.withColumn("prediction", predict_udf(struct("*")))
```