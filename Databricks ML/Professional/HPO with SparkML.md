# Native Spark ML HPO

```python
import os
import time
import mlflow
from pyspark.sql import SparkSession, DataFrame
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder


spark: SparkSession = SparkSession.builder.getOrCreate()
target = 'quality'
train_df: DataFrame = spark.createDataFrame([])
experiment_name_spark_cv = 'Model Tuning with Spark CV'

mlflow.set_registry_uri('databricks-uc')

exp_id = mlflow.set_experiment(experiment_name=experiment_name_spark_cv).experiment_id

if 'features' not in train_df.columns:
    feature_cols = [
        col for col in train_df.columns if col != target
    ]
    assembler = VectorAssembler(inputCols=feature_cols, 
                                outputCol='features')
    train_df_t = (assembler
                  .transform(train_df)
                  .select('features',target)
                  .na.drop()
                  )
else:
    feature_cols = [
        col for col in train_df.columns if col != target
    ]
    train_df_t = train_df
    
rf = RandomForestRegressor(assembler.getOutputCol(),
                           labelCol=target,
                           seed=10)

param_grid = (
    ParamGridBuilder()
    .addGrid(rf.numTrees, [5, 10, 20])
    .addGrid(rf.maxDepth, [2, 5, 10])
    .build()
)

evaluator = RegressionEvaluator(
    labelCol=target,
    feature_cols=rf.featuresCol,
    predictionCol='predictions',
    metricName='rmse'
)

cv = CrossValidator(
    estimator=rf,
    estimatorParamMaps=param_grid,
    evaluator=evaluator,
    numFolds=3.
    parallelizm=4 # ? wtf ?
)

with mlflow.start_run(run_name='spark_cv_rf', experiment_id=exp_id):
    try:
        start_time = time.perf_counter()
        cv_model = cv.fit(train_df_t)
        duration = time.perf_counter() - start_time
        mlflow.log_metric('training_duration', duration)
        
        # parse best params
        best_model = cv_model.bestModel
        train_predictions = best_model.transform(train_df_t)
        train_rmse = evaluator.evaluate(train_predictions)
        mlflow.log_metric('train_rmse', train_rmse)
        print(f'Best RMSE on training folds: {train_rmse}')
        
        # evaluate on test set
        test_predictions = best_model.transform(test_df)
        test_rmse = evaluator.evaluate(test_predictions)
        mlflow.log_metric('test_rmse', test_rmse)
        
        # log bset hyper-params
        best_num_trees = best_model.getNumTree
        best_max_depth = best_model.getOrDefault('maxDepth')
        mlflow.log_params('best_numTrees', best_num_trees)
        mlflow.log_params('best_maxDepth', best_max_depth)
        print(f'Best params saved')
        
        # log feature importances
        if hasattr(best_model, 'featureImportances'):
            importances = best_model.featureImportances
            feat_imp_map = dict(zip(feature_cols, importances.toArray()))
            mlflow.log_text(str(feat_imp_map), 'feature_importances.txt')
            print('Feature Importances detected and saved')
            
        avg_metrics = cv_model.avgMetrics
        print(f'HPO Combinations and Avg RMSE:')
        for i, param_map in enumerate(param_grid):
            avg_rmse = avg_metrics[i] if i < len(avg_metrics) else 'N/A'
            num_trees_val = param_map.get(rf.numTrees, 'N/A')
            max_depth_val = param_map.get(rf.maxDepth, 'N/A')
            print(f'Avg RMSE: {avg_rmse}, NumTrees: {num_trees_val}, MaxDepth: {best_max_val}')
            
    except Exception as e:
        print(f'Error while cross-validation: {e}')

mlflow.end_run()
print('CrossValidation complete. Check Mlflow UI for details')
```