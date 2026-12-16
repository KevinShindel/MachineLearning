# Install Requirements


```shell
pip install -U optuna optuna-integration mlflow
dbutils.library.restartPython()
```

```python
import optuna

optuna_sampler = optuna.samplers.TPESampler(
    consider_prior=True,
    n_startup_trials=3,
    seed=123
) 
```
# Define Objective Function

```python
from pyspark.ml.regression import LinearRegression, GBTRegressor, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from optuna.trial import Trial

class ObjectiveOptuna:
    
    def __init__(self, train_df, test_df, target):
        self.train_df = train_df
        self.test_df = test_df
        self.target = target
        
    def objective_sparkmodel_distributed(self, trial: Trial):
        model_name = trial.suggest_categorical("model", ["LinearRegression", 
                                                         "GBTRegressor",
                                                         "RandomForestRegressor"])
        
        match model_name:
            case "LinearRegression":
                model = LinearRegression(
                    featuresCol='features',
                    labelCol=self.target,
                    regParam=trial.suggest_float('reg_param', [0.0, 1.0]),
                    elasticNetParam=trial.suggest_float('elasticNetParam', [0.0, 1.0])
                )
        # ETC
        trained_model = model.fit(self.train_df)
        predictions = trained_model.transform(self.test_df)
        rmse = RegressionEvaluator(
            labelCol=self.target,
            predictionCol='prediction',
            metricName='rmse'
        ).evaluate(predictions)
        return rmse
```

# Mlflow Integration

```python
import os
import mlflow
import optuna
from optuna.integration.mlflow import MLflowCallback

# set up Mlflow experiment tracking
experiment_name_spark = os.path.join(
    os.path.dirname(
        dbutils.notebook,entry_point.getDbutils().notebook().getContext().notebookPath().get()
    ),
    "Model Tuning with Optuna"
)

mlflow.set_registry_uri('databricks-uc')

mlflow.set_experiment(experiment_name=experiment_name_spark)
experiment_id = mlflow.get_experiment_by_name(experiment_name_spark).experiment_id

def optuna_hpo_fn(n_trials: int, experiment_id: str, optuna_sampler) -> optuna.study.Study:
    mlflow_cb_spark = MLflowCallback(
        tracking_uri=mlflow.get_tracking_uri(),
        metrick_name='RMSE',
        create_experiment=False,
        mflflow_kwargs={"eperiment_id": experiment_id}
    )
    
    objective_fn = ObjectiveOptuna(train_df, 
                                   test_df,
                                   'quantity').objective_sparkmodel_distributed
    
    study = optuna.create_study(
        study_name='SparkModel Optuna Distributed HPO',
        sampler=optuna_sampler,
        load_if_exists=True,
        direction='minimize'
    )
    
    study.optimize(
        objective_fn,
        n_trials=n_trials,
        n_jobs=-1,
        callbacks=[mlflow_cb_spark]
    )
    
    best_trial = study.best_trial
    best_params = study.best_params
    best_score = best_trial.value
    # display results
    print(f'Best Trial Num: {best_trial.number}')
    print(f'Best Params: {best_params}')
    print(f'Best RMSE: {best_score}')
    
    with mlflow.start_run(run_name='best_trial_results'):
        mlflow.log_params(best_trial.params)
        mlflow.log_metric('Best RMSE', best_score)
        
    return study

```

## Single Node Study

```python
import mlflow

mlflow.autolog(log_models=False, disable=True)

single_node_study = optuna_hpo_fn(
    n_trials=10,
    experiment_id=experiment_id_spark,
    optuna_sampler=optuna_sampler
)
```