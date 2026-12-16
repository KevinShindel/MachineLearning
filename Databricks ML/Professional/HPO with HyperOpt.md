# HyperOpt with Spark Integration

- [PIP Page](https://pypi.org/project/hyperopt/)
- [HyperOpt Docs](https://hyperopt.github.io/hyperopt/)

```python
import mlflow
from pyspark.ml.regression import DecisionTreeRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline
import mlflow.pyspark
from pyspark.ml.feature import VectorAssembler

# set up Mlflow experiment tracking
experiment_name = 'Model Training with HyperOpt Spark'
mlflow.set_registry_uri('databricks-uc')
exp_id = mlflow.set_experiment(experiment_name=experiment_name).experiment_id

def train_tree(minInstancePerNode, maxBins):
    with mlflow.start_run(nested=True, experiment_id=exp_id):
        
        # assemble features
        assembler = VectorAssembler(
            inputCols=feature_cols,
            outputCol='features'
        )
        
        # Regressor
        dtr = DecisionTreeRegressor(
            labelCol=target,
            featuresCol=assembler.getOutputCol(),
            minInstancesPerNode=minInstancePerNode,
            maxBins=maxBins
        )
        if 'features' in train_df.columns:
            pipeline = Pipeline(stages=[assembler, dtr])
        else:
            train_df_t = train_df
            pipeline = Pipeline(stages=[dtr])
            
        model = pipeline.fit(train_df)
        
        evaluator = RegressionEvaluator(
            labelCol=target,
            predictionCol=dtr.predictionCol,
            metricName='rmse'
        )
        predictions = model.transform(test_df)
        test_metric = evaluator.evaluate(predictions)
        
        # log metric
        mlflow.log_metric('test_rmse', test_metric)
        
        return model, test_metric
    
    mlflow.end_run()


```

## Define train method for use HyperOpt

```python
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK

def train_with_hyperopt(params):
    minInstancePerNode = int(params['minInstancePerNode'])
    maxBins = int(params['maxBins'])
    
    initial_model, test_rmse = train_tree(minInstancePerNode=minInstancePerNode, maxBins=maxBins)
    
    loss = test_rmse
    return {'loss': loss, 'status': STATUS_OK}
```

## Define ParamGrid

```python
import mlflow

param_grid = {
    'minInstancePerNode': hp.uniform('minInstancePerNode', 10, 200),
    'maxBins': hp.uniform('maxBins', 2, 32)
}

algo = tpe.suggest

with mlflow.start_run(run_name='parallel_spark_hyperopt',
                      experiment_id=exp_id,) as parent_run:
    best_params = fmin(
        fn=train_with_hyperopt,
        space=param_grid,
        algo=algo,
        max_evals=8
    )
```

## Get best params and get final model

```python
best_minInstancePerNode = int(best_params['minInstancePerNode'])
best_maxBins = int(best_params['maxBins'])

final_model, best_rmse = train_tree(best_minInstancePerNode, best_maxBins)
```

## Display RMSE 

```python
from pyspark.ml.evaluation import RegressionEvaluator

evaluator = RegressionEvaluator(
    labelCol=target,
    metricName='rmse'
) 

initial_model_test_rmse = evaluator.evaluate(initial_model.transform(test_df))
final_model_test_rmse = evaluator.evaluate(final_model.transform(test_df))

print(f'Initial model RMSE: {initial_model_test_rmse}, Tuned Model RMSE: {final_model_test_rmse}')
```