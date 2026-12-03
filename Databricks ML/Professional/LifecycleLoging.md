
# Step 1. Load data from Feature Table


## Case 1: Using standard Spark DataFrame API
```python
training_df = (spark.read
                .format('delta')
                .table('wine_quality_features')
                .toPandas())
```

## Case 2: Using Feature Store API
```python
from databricks.feature_store import FeatureStoreClient

fs = FeatureStoreClient()
training_df = fs.read_table('wine_quality_features').toPandas()
```

## Case 3: Using mlflow data 
```python
import mlflow

training_df = mlflow.data.from_feature_table(
    name='wine_quality_features',
    version=1
).to_pandas()

# Or using delta table path
training_df = mlflow.data.load_delta(
    table_name='wine_quality_features',
    name='my_feature_table',
).toPandas()

training_df = training_df.drop(columns=['wine_id'], axis=1)
```

# Step 2. Split Train/Test

```python
from sklearn.model_selection import train_test_split

mapping = {'Low': 0., 'Average': 1., 'High': 2.}

training_df['pHCategory'] = training_df['pHCategory'].map(mapping)

target_col = 'quality'
X = training_df.drop(columns=[target_col])
y = training_df[target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.2, random_state=42)
```

# Step 3. Train and Track

```python
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

experiment_name='/Users/CurrentUserName/MyModelName'
mlflow.set_experiment(experiment_name=experiment_name)

run_name='MyRunName'
with mlflow.start_run(run_name=run_name) as run:
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    # fit model
    rf_clf.fit(X_train, y_train)
    
    # make predictions
    y_pred = rf_clf.predict(X_test)
    
    # Enable auto-logging
    mlflow.sklearn.autolog(
        log_input_examples=True,
        silent=True
    )
    
    # cal f1-score
    rf_clf_f1_score = f1_score(y_test, y_pred, average='macro')
    mlflow.log_metric('test_f1_score', rf_clf_f1_score)
    
    # log model
    mlflow.sklearn.log_model(
        rf_clf,
        artifact_path='model-artifacts',
        input_example=X_train[:3],
        signature=infer_signature(X_train, y_train)
    )
    
    model_uri = f'runs:/{run.info.run_id}/model-artifacts'
    

```

# Step 4. Access to Model Registry

```python
import mlflow

mlflow.set_registry_uri("databricks-uc")

# define the model name

model_name = 'catalog_name.schema_name.my_model_name'

# register the model in registry
registered_model = mlflow.register_model(model_uri=model_uri, name=model_name)
```


# Step 5. SetUp a Model Alias

```python
from mlflow.tracking.client import MlflowClient

# init an Mlflow Client
client = MlflowClient()

# assign a dev alias the model version 1
client.set_registered_model_alias(
    name=registered_model.name,
    alias='dev',
    version=registered_model.version
)
```

# Step 6. Deploy model to the Databricks Model Serving

```python
import mlflow
from mlflow.deployments import get_deploy_client

client = get_deploy_client('databricks')
endpoint_name = 'user-name-model'

# safe-check for endpoint existing
try:
    existing_endpoint = client.get_endpoint(endpoint_name)
    print(f'Endpoint: {endpoint_name} already exists')
except Exception as e:
    if 'RESOURCE_DOES_NOT_EXIST' in str(e):
        print(f'Creting endpoint')
        endpoint = client.create_endpoint(
            name=endpoint_name,
            config={
                "served_entities": [
                    {
                        "name": "my-model",
                        "entity_name": registered_model.name,
                        "entity_version": registered_model.version,
                        "workload_size": 'Small',
                        "scale_to_zero_enabled": True
                    }
                ],
                "traffic_config": {
                    "routes": [
                        {
                            "server_model_name": "my-model",
                            "traffic_percentage": 100
                        }
                    ]
                }
            }
        )
    else:
        print(f'An error ocured: {e}')
```