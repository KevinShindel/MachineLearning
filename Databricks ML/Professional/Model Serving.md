from databricks.sdk.service.serving import EndpointTagfrom databricks.sdk.service.serving import EndpointCoreConfigInputfrom databricks.sdk import FeatureEngineeringAPIfrom unicodedata import lookupfrom http import clientfrom optuna.integration import mlflow

## The Endpoint API for CI/CD

```python
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput, ServedEntityInput
)

w = WorkspaceClient()
w.serving_endpoints.create(
    name="feed-ads",
    config=EndpointCoreConfigInput(
        served_entities=[
            ServedEntityInput(
                entity_name="main.ml_models.ads",
                entity_version="1",
                workload_size="Small",
                scale_to_zero_enabled=True,
            )
        ]
    ),
)
```

## Real-Time Deployment with Model Serving

### Real-Time Deployment with Offline Feature Table

```python
from databricks.feature_engineering import FeatureEngineeringClient

# initialize client
fe = FeatureEngineeringClient()

# define PK
primary_key = 'CustomerID'

# read the feature table
feature_table_name = 'catalog_name.schema_name.features'
X_train_df = fe.read_table(name=feature_table_name)
X_train_pdf = X_train_df.drop(primary_key).toPandas()

# Read in reponse table
response_table_name = 'catalog_name.schema_name.response'
y_train_df = spark.read.table(response_table_name)
y_train_pdf = y_train_df.drop(primary_key).toPandas()
```

### Serve model using Databricks SDK

```python
import pandas as pd
import mlflow
from mlflow.traking import MlflowClient
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointTag

# point to UC model registry
mlflow.set_registry_uri('databricks-uc')
# init mlflow client
client = mlflow.MlflowClient()
# init workspace client
w = WorkspaceClient()

# define model name
model_name = 'catalog_name.schema_name.ml_model'
# parse model name from UC 
served_model_name = model_name.split('.')[-1]
# define the model name
endpoint_name = 'my_endpoint_name'

# get vrsion of our registered to UC a part
model_version_champion = client.get_model_version_by_alias(name=model_name,
                                                           alias='Champion').version  # Get Champ model

model_version_challenger = client.get_model_version_by_alias(name=model_name,
                                                             alias='Challenger').version  # Get Challenger model

print(f'Model Version Champion: {model_version_champion}')
print(f'Model Version Challenger: {model_version_challenger}')

## Configure Serving Endpoints
from databricks.sdk.service.serving import EndpointCoreConfigInput

enspoint_config_dict = {
    "served_models": [
        {
            "model_name": model_name,
            "model_version": model_version_champion,
            "scale_to_zero_enabled": True,
            "workload_size": "Small"
        },
        {
            "model_name": model_name,
            "model_version": model_version_challenger,
            "scale_to_zero_enabled": True,
            "workload_size": "Small"
        },
    ],
    "traffic_config": {
        "routes": [
            {"served_model_name": f"{served_model_name}-{model_version_champion}", "traffic_percentage": 50},
            {"served_model_name": f"{served_model_name}-{model_version_challenger}", "traffic_percentage": 50},
        ]
    },
    "auto_capture_config": {
        "catalog_name": "catalog_name",
        "schema_name": "schema_name",
        "table_name_prefix": "my_table_prefix"
    }
}

endpoint_config = EndpointCoreConfigInput.from_dict(enspoint_config_dict)

# Serve Endpoint

try:
    w.serving_endpoints.create_and_wait(
        name=endpoint_name,
        config=endpoint_config,
        tags=[EndpointTag.from_dict({"key": "my_tag", "value": "serve_fs_model_example"})]
    )
    print(f'Creatign endpoint {endpoint_name} with models: {model_name}')
except Exception as e:
    if 'already exists' in e.args[0]:
        print(f'Endpoint with name {endpoint_name} already exist')
    else:
        raise (e)

# verify endpoint creation
endpoint = w.serving_endpoints.wait_get_serving_endpoint_not_updating(endpoint_name)
assert endpoint.state.config_update.value == 'NOT_UPDATING' and endpoint.state.ready.value == 'READY', 'Endpoint not ready or failed'

## Query the Endpoint and Visualize
dataframe_records = X_train_pdf.sample(1000).to_dict('records')  # 1k sample records

print(' Inference results ')
batch_size = 100  # number of batch 
num_batches = len(dataframe_records) + batch_size // batch_size  # Total numbers of batches

all_predictions = []
all_models = []

# Process data in batches
for i in range(num_batches):
    batch_records = dataframe_records[i * batch_size: (i + 1) * batch_size]  # Slice batch

    query_response = w.serving_endpoints.query(name=endpoint_name, dataframe_records=batch_records)

    all_predictions.extend(query_response.predictions)
    all_models.extend([query_response.served_model_name] * len(query_response.predictions))

results_df = pd.DataFrame(
    {
        "prediction": all_predictions,
        "model_served": all_models
    }
)

# count ocurances
count_results = results_df['prediction'].value_counts().reset_index()
count_results.columns = ['prediction', 'count']

display(count_results)

model_cnt_results = results_df.groupby(['model_served', 'prediction']).size().reset_index(name='count')

display(model_cnt_results)
```


### Real-time preds with Online tables 

#### Step 1. Create Feature Function

```sql
CREATE OR REPLACE FUNCTION monthly_charge_avrg(TotalCharges DOUBLE, tenure DOUBLE)
       RETURNS DOUBLE
       LANGUAGE PYTHON AS
       $$
       avrg = TotalCharges / tenure
       return avrg
       $$
```

#### Step 2. Define Combined Features


```python
from databricks.feature_engineering import FeatureLookup, FeatureFunction, FeatureEnineeringClient

fe = FeatureEnineeringClient()
features_for_online_name = 'catalog_name.schema_name.online_features'
primary_key='CustomerID'

features = [
    FeatureLookup(
        table_name=features_for_online_name,
        lookup_key=primary_key
    ),
    FeatureFunction(
        udf_name='monthly_charge_avrg',
        output_table='m_charges_avrg',
        input_bindings={
            'TotalCharges': "TotalCharges",
            'tenure': 'tenure'
        }
    )
]
```


#### Step 3. Create Online Table

```python
from databricks.sdk.service.catalog import OnlineTable, OnlineTableSpec, OnlineTableSpecTriggeredSchedulingPolicy
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

online_table_name = 'catalog_name.schema_name.online_features_table'

try:
    w.online_tables.delete(online_table_name)
except:
    pass

# Enable CDF for online table 
spark.sql(f"""ALTER TABLE {features_for_online_name} SET TBLPROPERTIES (delta.enableChangeDataFeed = true) """)


## Create Online table

spec = OnlineTableSpec(
    primary_key_columns=[primary_key],
    source_table_full_name=features_for_online_table,
    run_triggered=OnlineTableSpecTriggeredSchedulingPolicy.from_dict({'triggered': 'true'}),
    perform_full_copy=True
)

online_table = OnlineTable(
    name=online_table_name,
    spec=spec
)

try:
    online_table_pipeline = w.online_tables.create_and_wait(table=online_table)
except Exception as e:
    if 'alredy exists' in e.args[0]:
        pass
    else:
        raise e
print(w.online_tables.get(online_table))
```

#### Step 4. Fit and Log model by Online Table

```python
import mlflow
from sklearn.tree import DecisionTreeClassifier

def fit_and_register_model(
feature_df, response_df, model_name_, random_state_=42, model_alias=None, training_set_spec_=None, is_online=False  
):
    clf = DecisionTreeClassifier(random_state=random_state_)
    if is_online:
        X = feature_df
        y = response_df
    else:
        feature_pdf = feature_df.df.toPandas() # instance of mlflow.data.Dataset 
        response_pdf = response_df.df.toPandas() # instance of mlflow.data.Dataset 
        dataset = feature_pdf.merge(response_pdf, on='CustomerID', how='inner')
        X,y = dataset.drop(columns=['CustomerID', 'Churn']), dataset['Churn']

    with mlflow.start_run(name=f'Train: {clf.__class__.__name__}'):
        mlflow.sklearn.autolog(
        log_input_examples=True,
        log_models=False,
        log_post_training_metrics=True,
        silent=True
        )
        clf.fit(X,y)
        
        if is_online:
            try:
                output_schema = _infer_schema(y)
            except Exception as e:
                warning.warn(f"Couldn't infer model output schema {e}")
                output_schema = None
            fe = FeatureEngineeringClient()
            # log the original dataset that supports logging
            fe.log_model(
                model=clf, 
                artifact_path='decision_tree_artifacts',
                flavor=mlflow.sklearn,
                training_set=training_set_spec_,
                output_schema=output_schema,
                registered_model_name=model_name_
                        )
        else:
            # log original dataset that supports mlflow logging
            mlflow.log_input(feature_df, 'training_features')
            mlflow.log_input(response_df, 'training_responses')
            input_example = X.sample(1)
            mlflow.sklearn.log_model(
sk_model=clf,
artifact_path='ml_model',
input_example=input_example,
registered_model_name=model_name_
            )
        # assign alias is provided
        time.sleep(8)
        latest_version = get_latest_version(model_name_)
        client.set_registerd_model_alias(model_name_, model_alias, latest_version)
    return clf
```

```python
training_set_spec = fe.create_training_set(
df=Y_train_df, # aka response_df
label='Churn', # aka target column
feature_lookups=features,
exclude_columns=[primary_key]
)
# load training dataframe based on defined feature-lookup
X_train_df = training_set_spec.load_df()
X_trainin_pdf2 = training_df.drop('Churn').toPandas()
y_trainin_pdf2 = training_df.select('Churn').toPandas()

fit_and_register_model(
X_trainin_pdf2, y_trainin_pdf2, model_name, 20, model_alias='Online', training_set_spec=training_set_spec, is_online=True)

```


#### Step 5. Deploy model with Online Table

```python
import pandas as pd
from collections import Counter

fs_endpoint_name_online = 'my_ml_endpoint_name'
fs_model_version = client.get_mdoel_version_by_alias(name=model_name, alias='Online').version

# conf endpoint
fs_endpoint_config_dict = {
    'served_models': [{
    'model_name': model_name,
    'model_version': fs_model_version,
'scale_to_zero_enabled': 'true',
'workload_size': 'Small'
}]   
}

fs_endpoint_config = EndpointCoreConfigInput.from_dict(fs_endpoint_config_dict)

try:
    w.serving_endpoints.create_and_wait(
    name=fs_endpoint_name_online, config=fs_endpoint_config,
    tags=[EndpointTag.from_dict({'key': 'my_tag_name', 'value': 'serve_fs_model_example'})])
    print(f'Creating endpoint: {fs_endpoint_name_online}')
except Exception as e:
    if 'already exists' in e.args[0]:
        pass
    else:
        raise e

dataframe_records_lookups_only = X_train.select('CustomerID').limit(1000).to_dict('records')

print('Inference results')

query_response = w.serving_endpoints.query(
    name=fs_endpoint_name_online,
    dataframe_records=dataframe_records_lookups_only
)

prediction_counts = Counter(query_response.predictions)

df_counts = pd.DataFrame.from_dict(prediction_counts, orient='index', columns=['Count']).reset_index()

df_counts = df_counts.rename(columns={'index': 'predictions'})

display(df_counts)

```

### Custom Model 

```python
import pandas as pd
import mlflow
from sklearn.tree import DecisionTreeClassifier

# Create Wrapper

class CustomProbaModel(mlflow.pyfunc.PythonModel):

    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input: pd.DataFrame) -> pd.DataFrame:
        prediction_probabilities = self.model.predict_proba(model_input)
        predictions = self.model.predict(model_input)

        class_labels = ['No', 'Yes']
        result = pd.DataFrame(
            prediction_probabilities, columns=[f'prob_{label}' for label in class_labels] # prob_Yes, prob_No
        )
        result['prediction'] = predictions
        return result

clf = DecisionTreeClassifier()
clf.fit(X, y)

wrapped_model = CustomProbaModel(model=clf)

input_example = X_train.sample(1)
output_example = wrapped_model.predict([], input_example)

signature = mlflow.models.signature.infer_signature(input_example, output_example)

custom_model_name = 'catalog_name.schema_name.custom_ml_model'

with mlflow.start_run(run_name='Custom ML model'):
    mlflow.pyfunc.log_model(
        python_model=wrapped_model, input_example=input_example, signature=signature, registered_model_name=custom_model_name
)
```