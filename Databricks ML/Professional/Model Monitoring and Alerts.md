### Jobs params intercept

```text
{{tasks.Alert_Unusual_Patterns.values.unusual_pattern_status}} == unusual_pattern_detected
```

## SetUp Notebook params

```python
dbutils.jobs.taskValues.set(key='unusual_pattern_status', value='no_unusual_pattern_detected')
```


## Model Monitoring Pipeline

Step 1. Train Model + Deploy Model via Databricks REST API

Step 2. Model Performance test
- Load model -> Do Batch Prediction using Databricks Endpoint -> Calculate Metrics + API test

```python
import matplotlib.pyplot as plt
import requests
import os
import json
import numpy as np

max_workers = os.cpu_count() * 2
num_requests = 100
# Generate sample data 
input_data = {"dataframe_split": X_test.sample(1).to_dict('split')}


def send_request(data, token):
    headers = {
        "Authorization": f'Bearer {token}',
        "Content-Type": "application/json"
    }
    start_time = time.time()
    response = request.post(url=endpoint_url,
                            headers=headers,
                            json=data)
    end_time = time.time()
    latency = round(end_time - start_time, 3)
    success = response.status_code == 200
    return latency, success, response


# Perform the test using Threads

def perform_test(num_requests, input_data):
    latencies = []
    successes = []
    responses = []

    with ThreadPoolExecutor(max_workes=max_workers) as executor:
        futures = [executor.submin(send_request, input_data) for _ in range(num_requests)]
        for future in futures:
            latency, success, response = future.result()
            latencies.append(latency)
            successes.append(success)
            responses.append(response)
    return latencies, successes, responses


# Run perf test

latencies, successes, responses = perform_test(num_requests, input_data)

# calc perf metrics
avg_latency = np.mean(latencies)
througput = num_requests / sum(latencies)
error_rate = (1 - np.mean(successes)) * 100

# display perf metrics
print(f'Avg Latency: {avg_latency}')
print(f'Throughput: {througput}')
print(f'Err rate: {error_rate}')

# generate report
performance_metrics = {
    'average_latency': avg_latency,
    'throughput': througput,
    'error_rate': error_rate
}

# save report
try:
    with open('performance_metrics.json', 'r') as file:
        existing_data = json.load(file)
        if isinstance(existing_data, list):
            existing_data.append(performance_metrics)
        else:
            existing_data = [existing_data, performance_metrics]
except FileNotFoundError:
    existing_data = [performance_metrics]
with open('performance_metrics.json', 'w') as file:
    json.dump(existing_data, file, indent=4)

# diagnose reponse statuses
for resp in responses:
    if not resp.ok:
        print(f'Failed Response: {resp.text}')
        break

# visualize latency distribution
plt.hist(latencies, bins=30, edgecolor='black')
plt.xlabel('Latency ( seconds )')
plt.ylabel('Frequency')
plt.title('Latency Distribution')
plt.show()

# Save results to a Dataframe and export to csv
results_df = pd.DataFrame({
    'latency': latencies, 'success': successes
})
results_df.to_csv('performance_test_result.csv', index=False)

# show df
results_df.head(5)
```

Step 3. Model Prediction Analysis

Step 4. Summary Report


## Create Monitoring Tables

- Monitor Key Metrics: nulls cnt, zeros cnt, avg, distincts, max, min, stdev, median, quantiles, row cnts.
- Monitor Data Slices: by columns or predicates: car_total > 1000
- Time Granularity: per day, 5 min or over n weeks
- Source quality: tables, views, ml models etc.

## Monitoring Visualization

- Dashboards and Alerts: Use Gini to generate visualize metrics & trends
- Scheduled SQL Alert execution
- Notification Channels: Email, Slack, Webhook, Teams, PagerDuty

```python
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import (MonitorInferenceLog ,
                                            MonitorInferenceLogProblemType,
                                            MonitorInfoStatus,
                                            MonitorRefreshInfoState, MonitorMetric)

w= WorkspaceClient()

table_name = 'catalog_name.schema_name.model_logs'
baseline_table_name = 'catalog_name.schema_name.baseline_features'

PROBLEM_TYPE = MonitorInferenceLogProblemType.PROBLEM_TYPE_CLASSIFICATION

GRANULARITY = ['1 day']

ASSETS_DIR = 'Workspace/Users/username/lakehouse_monitoring/model_logs/'

SLICING_EXPRS = ['Age < 2', 'Age > 15', 'Sex = 1', 'HighCol = 1']

# creating monitor for model_logs

info = w.quality_monitors.create(
    table_name=table_name,
    inference_log=MonitorInferenceLog(
        timestamp_col='timestamp',
        granularities=GRANULARITY,
        model_id_col='model_id',
        prediction_col='Diabetes_binary',
        problem_type=PROBLEM_TYPE,
        label_col='labeled_data'
    ),
    baseline_table_name=baseline_table_name,
    slicing_exprs=SLICING_EXPRS,
    output_schema_name='catalog_name.schema_name',
    assets_dir=ASSETS_DIR
)

# await for creation
import time

while info.status == MonitorInfoStatus.MONITOR_STATUS_PENDING:
    info - w.quality_monitors.get(table_name=table_name)
    time.sleep(10)

assert info.status == MonitorInfoStatus.MONITOR_STATUS_ACTIVE, 'Error creating monitor'

# check monitor table refreshing cycle
refreshes = w.quality_monitors.list_refreshes(table_name=table_name).refreshes
assert len(refreshes) > 0

run_info = refreshes[0]
while run_info.state in (MonitorRefreshInfoState.PENDING, MonitorRefreshInfoState.RUNNING):
    run_info = w.quality_monitors.get_refresh(table_name=table_name, refresh_id=run_info.refresh_id)
    time.sleep(30)

assert run_info.state == MonitorRefreshInfoState.SUCCESS, "Monitor Refresh Failed"

# Create Monitor Dashboard

workspace_url = spark.conf.get('spark.databricks.workspaceUrl')

# Construct the monitor dashboard URL
monitor_dashboard_url = f'https://{workspace_url}/explore/data/catalog_name/schema_name/model_logs?o={schema_name}&activeTab=quality'

print(f'Monitor Dashboard URL: {monitor_dashboard_url}')

# Display profile metrics table
profile_table = 'catalog_name.schema_name.model_logs_profile_metrics'
profile_df = spark.read.table(profile_table)

display(profile_df.orderBy(F.rand().limit(10)))

# Display Drift Metrics Table

drift_table_name = 'catalog_name.schema_name.model_logs_drift_metrics'
display(spark.read.table(drift_table_name).orderBy(F.rand()).limit(10))

# Look at fairness and bias metrics

fb_cols = ['window', 'model_id', 'slice_key', 'slice_value',
           'predictive_parity', 'predictive_equality',
           'equal_opportunity', 'statistical_parity']
fb_metrics_df = profile_df.select(fb_cols).filter((F.col('column_name') == ':table') & (F.col('slice_value') == True))

display(fb_metrics_df.orderBy(F.rand()).limit(10))
```

## Additional info about Metrics Table

- Default store in default DB
- create_monitor additionally create two tables: `profile_metrics` and `drift_metrics` 
- Table naming - table_name + _profile_metrics and table_name + _drift_metrics


## Handling Drift Detection and Triggering Retraining

Steps: 
1. **Analyze Metrics** - Load and analyze drift metrics and detect drift
2. **Trigger Retraining** - Retrain the model if drift detected
3. **Trigger Redeployment** - Redeploy the model if retraining is triggered
4. **SetUp Alerts** - Set Up SQL alerts to notify the team of significant changes or anomalies in the drift metrics

### Analyze Drift Metrics

```python
import pandas as pd
import json

# load the drift metrics data from delta table
drift_table = 'catalog.schema.model_logs_dirft_metrics'
drift_metrics_df = spark.read.table(drift_table)

# Convert into Pandas DF
data = drift_metrics_df.toPandas()

# convert Timestamp obj to strings in 'window' and 'window_cmp'
def conv_ts_2_str(d):
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, pd.Timestamp):
                d[k] = v.isoformat()
            elif isinstance(v, dict):
                d[k] = conv_ts_2_str(v) # recursion are used
    return d

data['window'] = data['window'].apply(conv_ts_2_str)
data['window_cmp'] = data['window_cmp'].apply(conv_ts_2_str)

# ensure json fields are strings
data['window'] = data['window'].apply(json.dumps)
data['window_cmp'] = data['window_cmp'].apply(json.dumps)
data['ks_test'] = data['ks_test'].apply(json.dumps) if data['ks_test'].notna().all() else None
data['chi_sqrt_test'] = data['chi_sqrt_test'].apply(json.dumps) if data['chi_sqrt_test'].notna().all() else None

# Convert JSON string in 'window' and 'window_cmp' to dictionaries
for idx, row in data.iterrows():
    row['window'] = json.loads(row['window'])
    row['window_cmp'] = json.loads(row['window_cmp'])
    row['ks_test'] = json.loads(row['ks_test']) if row['ks_test'] else None
    row['chi_sqrt_test'] = json.loads(row['chi_sqrt_test']) if row['chi_sqrt_test'] else None

# Analyze the drift metrics
drift_th = {
    'js_dist': 0.7,
    'ks_stat': 0.4,
    'ks_pvalue': 0.05,
    'wasserstein_dist': 0.7,
    'population_stability_index': 0.7,
    'chi_squared_stat': 0.4,
    'chi_squared_pvalue': 0.05,
    'tv_distance': 0.7,
    'l_infinity_distance': 0.7
}

def check_drift(row: pd.Series) -> bool:
    if row['js_distance'] is not None and row['js_distance'] > drift_metrics_df['js_distance']:
        return True
    # TODO: add additional checks for other fields
    return False

data['drift_detected'] = data.apply(check_drift, axis=1)

# display rows with drift detected
drifted_rows = data[data['drift_detected'] == True]
non_drifted_rows = data[data['drift_detected'] == False]

print(f'Rows with drift detected: {drifted_rows.count().sum()}')
print(f'Rows with no drift detected: {non_drifted_rows.count().sum()}')
```

### Trigger Re-Training

```python
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from mlflow.models.signature import infer_signature
import mlflow

drifted_rows = pd.DataFrame([])

if not drifted_rows.empty:
    print('Drift detected. Retraining and redeploying the model...')
    
    # prepare data for re-training
    dtc = DecisionTreeClassifier()
    dtc_model = dtc.fit(X_train, y_train)
    signature = infer_signature(X_train, y_train)
    
    mlflow.sklearn.log_model(
        sk_model=dtc_model,
        artifact_path='model-artifacts',
        signature=signature,
        registered_model_name=dtc_model.__class__.__name__
    )
```


[Dtabricks SQL Alerts](https://docs.databricks.com/aws/en/sql/user/alerts#create-an-alert)