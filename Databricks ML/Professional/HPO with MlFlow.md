# Optuna–MLflow Integration

Description: Optuna's integration with MLflow allows for efficient tracking of hyperparameters and metrics across all Optuna trials. This is achieved using the MLflowCallback from the optuna-integration package — pass it to study.optimize() and every trial is automatically logged as a child MLflow run. A parent run groups all trials under a single experiment entry, keeping the Databricks Experiments UI organized and every trial drillable.

Use **MLflowCallback** as  automatic trial logging

Example:

```python
from optuna_integration import MLflowCallback
import mlflow

mlflow_callback = MLflowCallback(
    tracking_uri="databricks",
    metric_name="accuracy",
    mlflow_kwargs={"experiment_id": "YOUR_EXPERIMENT_ID"},
)

study = optuna.create_study(direction="maximize")

study.optimize(objective, n_trials=50,
               callbacks=[mlflow_callback])
```

Parent–Child Run Organization

Example:

```python
with mlflow.start_run() as parent_run:

    study.optimize(objective, n_trials=50,
                   callbacks=[mlflow_callback])

    best = study.best_trial

    mlflow.log_metric("best_accuracy", best.value)
    mlflow.log_params(best.params)
```
<hr />

# Hyperparameter Tuning with Optuna

Step 1: Install the required libraries

```python
%pip install -U -qq optuna optuna-integration
dbutils.library.restartPython()
```

Step 2. Prepare dataset

```python
# Load and prepare your dataset
table_name = 'catalog_name.schema_name.diabetes'
diabetes_dataset = spark.read.table(table_name)
diabetes_pdf = diabetes_dataset.drop('unique_id').toPandas()
```

Step 3. Train/Test Split

```python
from sklearn.model_selection import train_test_split

# split target vatiable
target_col = 'Diabetes_binary'
X = diabetes_pdf.drop(target_col, axis=1)
y = diabetes_pdf[target_col]

X_train, X_test, y_train, y_test = train_test_split(X,y, train_size=0.3, random_state=42)

y_train = y_train.astype(float)
y_test = y_test.astype(float)
```

Step 3. HPO

```python
import optuna
import mlflow
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_validate
from mlflow.models.signature import infer_signature

# Define the objective funcion
def objective(trial: optuna.trial.Trial):
    params = {
        'criterion': trial.suggest_categorical('criterion', ['gini', 'entropy']),
        'max_depth': trial.suggest_int('max_depth', 5, 50),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 40)
    }
    
    # Start an MlFlow run for logging
    with mlflow.start_run(nested=True, run_name=f'Model Tuning with Optuna - Trial {trial.number}')
        mlflow.log_params(params)
        
        dtc = DecisionTreeClassifier(**params)
        scoring_metrics = ['accuracy', 'precision', 'recall', 'f1']
        cv_results = cross_validate(dtc, X_train, y_train, cv=5, scoring=scoring_metrics, return_estimator=True)
        
        # log cross-validation metrics to MlFlow
        for metric in scoring_metrics:
            mlflow.log_metric(f'cv_{metric}', cv_results[f'test_{metric}'].mean())
            
        # Train the model on the full training set
        final_model = DecisionTreeClassifier(**params)
        final_model.fit(X_train, y_train)
        
        # create input signature
        input_example = X_train.iloc[0]
        signature = infer_signature(input_example, final_model.predict(input_example))
        
        # log the model with input signature
        mlflow.sklearn.log_model(final_model,
                                 name='decision_tree_model',
                                 signature=signature,
                                 input_example=input_example)
        
        # Compute the mean from cross-validation
        f1_score_mean = cv_results['test_f1'].mean()
        
        # Metric to be minimized
        return -f1_score_mean
```


Step 4. Prune Model Register [Optional]

```python
import mlflow
import optuna

experiment_name = f'/Users/user_name/HPO_with_Optuna'
print(f'Experiment name: {experiment_name}')

mlflow.set_experiment(experiment_name)
experiment_id = mlflow.get_experiment_by_name(experiment_name).experiment_id
print(f'Experiment ID: {experiment_id}')

print('Prune old runs')

runs = mlflow.search_runs(experiment_ids=[experiment_id], output_format='pandas')

if runs.empty:
    print('No runs found')
else:
    for run in runs['run_id']:
        mlflow.delete_run(run_id=run)
        print(f'Deleted run: {run}')
    print('All runs have been deleted')
    
    
study = optuna.create_study(study_name='optuna_hpo', direction='minimize')

with mlflow.start_run(run_name='demo_optuna_hpo') as parent_run:
    # run optimization
    study.optimize(
        objection,
        n_trials=10,
        n_jobs=-1
    )
```

Step 5. Review Experiment Results

```python
import mlflow
from mlflow.entities import ViewType

search_run_pdf = mlflow.search_runs(
    experiment_ids=[experiment_id],
    order_by=['metrics.cv_f1 DESC'],
    max_results=1
)

display(search_run_pdf)
```

Step 6. Load best model

```python
import mlflow
import json

run_id = search_run_pdf['run_id'].first()
experiment_id = search_run_pdf['experiment_id'].first()

print(f'Run ID: {run_id}')
print(f'Experiment ID: {experiment_id}')

input_example = X_test.iloc[0]

model_uri = f'runs://{run_id}/decision_tree_model'

loaded_model = mlflow.pyfunc.log_model(model_uri)

# retrieve model params
client = mlflow.MlflowClient()
params = client.get_run(run_id).data.params

# display model params 
print('Best model params')
print(json.dumps(params, indent=4))

# Optional Sanity Check 
pred = loaded_model.predict(input_example)
print(f'Prediction: {pred}')

input_example['prediction'] = pred

display(input_example)
```

 Step 7. Register model to Unity Catalog

```python
import mlflow

mlflow.set_registry_uri('databricks-uc')
model_uri = f'runs://{run_id}/decision_tree_model'
mlflow.register_model(model_uri=model_uri, name='catalog_name.schema_name.demo_optuna_model')
```