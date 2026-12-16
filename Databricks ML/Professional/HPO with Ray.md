# Installation

```shell
pip install ray[tune]
dbutils.library.restartPython()
```

# Available Search Algorithms
Description:  the search algorithm decides which configurations to try next. Ray Tune defaults to random search, but plugs into Bayesian and gradient-free libraries for smarter, adaptive search.

| Search Algorithm | Summary |
| --- | --- |
| Random / Grid search | Random search / grid search (default) |
| AxSearch | Bayesian / Bandit optimization|
|HyperOptSearch|	Tree-Parzen Estimators|
|BayesOptSearch|	Bayesian optimization|
|TuneBOHB	| Bayesian Opt / HyperBand|
|NevergradSearch|	Gradient-free optimization|
|OptunaSearch	|Optuna search algorithms|
|ConcurrencyLimiter	|Limit concurrent trials|

# Tune Schedulers
Description: a scheduler manages trials while they run — stopping weak ones early, pausing and resuming to save resources, or mutating hyperparameters — using a metric to decide what is working.

```python
tuner = tune.Tuner(
    train_fn,
    tune_config=tune.TuneConfig(
        scheduler=ASHAScheduler(),
        metric="loss", mode="min",
        num_samples=10),
    param_space=config)
```

# Trials
Description: a trial is a single run for one hyperparameter combination. `Tuner.fit()` launches and manages all trials and returns a `ResultGrid` once they finish.

```python
space = {"a": tune.uniform(0, 1), "b": tune.uniform(0, 1)}
tuner = tune.Tuner(
    trainable, param_space=space,
    tune_config=tune.TuneConfig(num_samples=10))
tuner.fit()
```

# Analysis

**Explained**:  after tuning, the ResultGrid holds everything — per-trial logs, metrics and checkpoints, plus experiment-level insight. Pull out the best result, export a DataFrame, or plot a metric over time.

```python
results = tuner.fit()

best_result = results.get_best_result()      # Best result object
best_config = best_result.config             # Best trial's hyperparameters
best_logdir = best_result.path               # Best trial's directory
best_checkpoint = best_result.checkpoint     # Best trial's checkpoint
best_metrics = best_result.metrics           # Best trial's last results
best_result_df = best_result.metrics_dataframe   # As a pandas DataFrame

# A DataFrame of results filtered by metric / mode
df = results.get_dataframe(filter_metric="score", filter_mode="max")

# Plot a metric over training iterations for the best trial
best_result.metrics_dataframe.plot("training_iteration", "mean_accuracy")
```

# A complete Ray Tune run

```python
import ray
from ray import tune, train
from ray.tune.search.basic_variant import BasicVariantGenerator
from ray.tune.schedulers import ASHAScheduler

# Define the objective function
def train_fn(config):
    score = config["param"] ** 2   # Example computation
    train.report({"score": score})

# Define the search space
search_space = {"param": tune.uniform(-10, 10)}

# Run the tuning process
tuner = tune.Tuner(
    train_fn,
    param_space=search_space,
    tune_config=tune.TuneConfig(
        metric="score", mode="min",
        search_alg=BasicVariantGenerator(),
        scheduler=ASHAScheduler()),
)
results = tuner.fit()

print("Best Config:", results.get_best_result().config)
```

## Function trainable (XGBoost)

```python
import xgboost as xgb

def train_function(config):
    context = get_context()   # Access trial metadata

    # Define model parameters
    params = {"objective": "reg:squarederror", "eval_metric": "rmse",
              "max_depth": config["max_depth"]}

    # Train the model
    model = xgb.train(params, dtrain,
                      num_boost_round=config["num_boost_round"])

    # Report RMSE and save a checkpoint
    tune.report(rmse=float(model.eval(dtrain).split(":")[-1]))

    # Log experiment directory and trial ID
    print(f"Trial {context.trial_id} running in {context.experiment_dir}")
```
## Search Space Example 

```python
tuner = tune.Tuner(
    trainable,
    param_space={
        "param1": tune.choice([True, False]),
        "bar": tune.uniform(0, 10),
        "alpha": tune.sample_from(lambda _: np.random.uniform(100) ** 2),
        "const": "hello"})   # constant

```