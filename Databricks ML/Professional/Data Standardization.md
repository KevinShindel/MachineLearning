## Feature Scaling on Databricks

Description: `Feature scaling transforms numeric features so that their magnitudes are comparable. It does not change the order of the values, but it changes their units and range. The most common form is z-score standardization: subtract the mean and divide by the standard deviation.`

standardization formula: `z_score = (x - x.mean) / x.std`

On Databricks, each variant is a Spark ML estimator that learns its parameters from the data you fit it on:

| Variant |	What it produces |	Spark ML class| Good fit for |
| --- | --- | --- | --- |
| Z-score standardization	| Mean ≈ 0, standard deviation ≈ 1 (with withMean=True)	| StandardScaler	| Numeric features in different units, without severe outliers |
| Min–max scaling	| Values mapped to a range, [0, 1] by default	| MinMaxScaler	| Models that need bounded inputs |
| Robust scaling	| Scaled by the IQR; also centered on the median with withCentering=True | RobustScaler	| Features with many outliers|


## Which Models Benefit from Scaling

| Model |	Why scaling helps |
| --- | --- |
| All models | Scale increases numerical stability and reduces the risk of overflow/underflow. |
| Tree-based models (Decision Trees, Random Forests, Gradient Boosted Trees) | Do not Scale - it does not affect the model's performance because they are invariant to monotonic transformations of the features. |


## Signs You Need to Scale

- **Feature scale disparities** — TotalCharges (up to several thousand dollars) alongside SeniorCitizen (0 or 1). A scale-sensitive model is dominated by the larger feature if you don't scale.
- **Gradient-based optimizers running slowly** — large condition numbers slow convergence.
- **Distance-based methods (KNN, K-Means)** giving counter-intuitive neighbors — usually one dominant-scale column hijacking the distance metric.
- **Regularized linear models** penalizing the wrong features — small-scale features accumulate large coefficients and get over-penalized by L1/L2.

## Three Spark ML Scalers

| Scaler	| What it does |	Spark ML class | 
| --- | --- | --- |
| StandardScaler | Mean 0, std 1 (z-score) | pyspark.ml.feature.StandardScaler | 
| MinMaxScaler |	Scale to [0, 1] | pyspark.ml.feature.MinMaxScaler |
| RobustScaler |	Scale by IQR (center on the median with withCentering=True) — outlier-resistant | pyspark.ml.feature.RobustScaler |


## Build and Validate a Scaling Pipeline

```python
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, VectorAssembler, StandardScaler, StringIndexer, OneHotEncoder

num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = ["Contract", "PaymentMethod"]

pipeline = Pipeline(stages=[
    # Numeric branch: impute -> assemble -> scale
    Imputer(inputCols=num_cols, outputCols=[f"{c}_imp" for c in num_cols], strategy="median"),
    VectorAssembler(inputCols=[f"{c}_imp" for c in num_cols], outputCol="num_vec"),
    StandardScaler(inputCol="num_vec", outputCol="num_scaled", withMean=True, withStd=True),
    # Categorical branch: index -> one-hot (not scaled)
    StringIndexer(inputCols=cat_cols, outputCols=[f"{c}_idx" for c in cat_cols], handleInvalid="keep"),
    OneHotEncoder(inputCols=[f"{c}_idx" for c in cat_cols], outputCols=[f"{c}_ohe" for c in cat_cols]),
    # Join the branches into one vector
    VectorAssembler(inputCols=["num_scaled"] + [f"{c}_ohe" for c in cat_cols], outputCol="features"),
])

pipeline_model = pipeline.fit(train_df)          # means and standard deviations come from training data only
train_out = pipeline_model.transform(train_df)
test_out = pipeline_model.transform(test_df)
```

Then validate the result. On the training data, each scaled column should have a mean of about 0 and a standard deviation of about 1. On the test data the values are close to, but not exactly, 0 and 1, because the scaler reuses the training statistics. That is expected, and it is what keeps the test set honest.

```python
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array

scaled = vector_to_array("num_scaled")
stats = [F.round(F.avg(scaled[i]), 2).alias(f"{c}_mean") for i, c in enumerate(num_cols)] + \
        [F.round(F.stddev(scaled[i]), 2).alias(f"{c}_std") for i, c in enumerate(num_cols)]

display(train_out.select(stats))   # mean ~ 0 and std ~ 1 on the training data
display(test_out.select(stats))    # close to, but not exactly, 0 and 1 on the test data
```

## Sensitivity to Outliers (for Z-score)
Z-score scaling does not require a feature to be normally distributed. However, the mean and standard deviation are sensitive to extreme values, so for heavily skewed or outlier-heavy features, consider one of the following alternatives:

1. **RobustScaler** — uses median and IQR, making it resistant to outliers
2. **Log-transform** first, then standardize
3. **MinMaxScaler** when you need a bounded range (e.g., for neural network inputs) — but note that MinMaxScaler is itself highly sensitive to outliers, since a single extreme value compresses all other data into a narrow band