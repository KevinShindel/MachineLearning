## Common Regression Metrics

| Metric |	Description	| Direction | Code |
|--------|----------------|-----------|------|
| R² (Coefficient of Determination)	| Measures how well the model explains the variation in the target variable. At most 1 (a perfect fit); can be negative when the model is worse than predicting the mean. |	Larger is better | r2 = r2_score(y_true, y_pred)|
| Mean Absolute Error (MAE)	| Average absolute difference between actual and predicted values.	| Lower is better | mae = mean_absolute_error(y_true, y_pred) |
| Mean Squared Error (MSE)	| Average of squared differences between actual and predicted values. Squaring gives higher weight to large errors.	| Lower is better | mse = mean_squared_error(y_true, y_pred) |
| Root Mean Squared Error (RMSE)	| Square root of MSE, making it interpretable in the original units of the target.	| Lower is better | rmse = mean_squared_error(y_true, y_pred, squared=False) |



## Classification Metrics

- **True Positive** (TP) — predicted positive, actual positive. Correctly identified what we were looking for.
- **False Negative** (FN) — predicted negative, actual positive. Missed it. Can be very costly: missed disease, missed fraud, missed security breach.
- **False Positive** (FP) — predicted positive, actual negative. False alarm. Creates noise, wasted effort, and sometimes harm.
- **True Negative** (TN) — predicted negative, actual negative. Correctly said "nothing here." Often the largest cell on imbalanced data, which is why raw accuracy can be misleading.

### Accuracy, Precision, Recall, and F1 Score

| Metric |	Description	| When to Prioritize | Code |
|--------|----------------|-------------------| --- |
| Accuracy |	Proportion of correctly classified instances. Can be misleading for imbalanced datasets. |	Balanced class distributions | accuracy = accuracy_score(y_true, y_pred) |
| Precision |	Of all predicted positives, how many are actually positive. TP / (TP + FP)	False positives are costly (e.g., spam filter) | False positives are costly (e.g., spam filter) | precision = precision_score(y_true, y_pred) |
| Recall (Sensitivity) |	Of all actual positives, how many were correctly identified. TP / (TP + FN)	False negatives are costly (e.g., disease detection) | False negatives are costly (e.g., disease detection) | recall = recall_score(y_true, y_pred) |
| F1 Score |	Harmonic mean of precision and recall. Balances both concerns in a single number.	Need balance between precision and recall | Need balance between precision and recall | f1 = f1_score(y_true, y_pred) |



###  Choosing Between Precision, Recall, and F1

- **Precision**
- - What: Minimize False Positives
- - When: High precision is crucial when false positives are costly.
- - Example: Spam filter — ensure emails marked spam are truly spam.
- **Recall** 
- - What: Capture All Positives
- - When: High recall is important when missing positives is costly.
- - Example: Medical diagnosis — identify all patients with a disease.
- **F1 Score**
- - What: Balance Precision & Recall
- - When: F1 is useful when you need a balance between precision and recall.
- - Example: Search engine — retrieve relevant docs, minimize noise.


### Log loss
Log loss — also called cross-entropy — measures how well your model's predicted probabilities match the true labels.
Description: ...
Using case: ...

# TODO: add image
![]()

Code: 
```python
from sklearn.metrics import log_loss
ll_value = log_loss(y_true, y_pred_proba)
```

**ROC/AUC**
- ROC-AUC measures how well your model separates the two classes across every possible threshold.
- **Description**: The ROC curve plots true positive rate against false positive rate at each threshold, and AUC is the area under that curve — 0.5 is random, 1.0 is perfect. It's threshold-independent, which makes it great for comparing models without committing to a specific decision boundary.

- **Using case**: ...
### TODO: add image
![]()
**Code**: 
```python
from sklearn.metrics import roc_auc_score
auc_value = roc_auc_score(y_true, y_pred_proba)
```


## Clustering Metrics

### Silhouette Score
- **Description**: For unsupervised clustering you don't have labels, so you can't use accuracy or AUC. The most common metric is the silhouette score — for each point, how close it is to its own cluster versus the next-nearest one. It ranges from −1 to 1; higher is better. The visual below contrasts a low silhouette score (clusters bleed into each other) with a high one (clusters are well-separated).
- **High Silhouette Score**: Clusters are well-separated and dense.
- **Low Silhouette Score**: Clusters are overlapping or not well-defined.
- **Use case**: Evaluate clustering quality when ground truth labels are not available.
### TODO: add image
![]()
- **Code**:
```python
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
labels = kmeans.fit_predict(X)
s_score = silhouette_score(X, labels)
```

### The Elbow Method

- **Description**: K-Means is the classic clustering algorithm. You pick K, the number of clusters, and the algorithm iteratively assigns points to the nearest cluster centroid and then recomputes centroids until they stop moving. Simple, fast, and surprisingly effective — but you have to choose K, and the algorithm assumes clusters are roughly spherical and similar in size. Those assumptions don't always hold, which is why alternatives such as DBSCAN or Gaussian mixtures — which relax them — exist.
- **Use case**: Determine the optimal number of clusters (K) by plotting the within-cluster sum of squares (WCSS) against different values of K. The "elbow" point indicates the optimal K.
- **Code**:
```python
from sklearn.cluster import KMeans
from kneed import KneeLocator

k_values = range(1, 7)
inertia_values = [
    KMeans(n_clusters=k, random_state=42, n_init=10).fit(X).inertia_
    for k in k_values
]

knee_locator = KneeLocator(k_values, inertia_values, curve="convex", direction="decreasing")
optimal_k = knee_locator.elbow
```

# TODO: Visualize the elbow plot and silhouette score for different K values to help determine the best number of clusters.
# TODO: Visualize clusters using next code :

```python
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.decomposition import PCA
from scipy.spatial import ConvexHull

# convert Spark to Pandas DataFrame
pandas_df = cluster_spark_df.toPandas()

# define color palette
num_clusters = len(pandas_df['cluster'].unique())
colors = sns.color_palette("hsv", num_clusters) # distinct colors for each cluster

plt.figure(figsize=(10, 8))

# Scatter plot with better visualization of clusters
for cluster, color in zip(num_clusters, colors):
    subset = pandas_df[pandas_df['cluster'] == cluster]
    
    plt.scatter(
        subset['feature1'],  # replace with your actual feature names
        subset['feature2'],  # replace with your actual feature names
        label=f'Cluster {cluster}',
        color=color,
        alpha=0.6,
        edgecolor='k'
    )
    # Using ConvexHull to draw boundaries around clusters
    if len(subset) >= 3:  # ConvexHull requires at least 3 points
        hull = ConvexHull(subset[['feature1', 'feature2']])  # replace with your actual feature names
        for simplex in hull.simplices:
            plt.plot(
                subset.iloc[simplex, 0],  # feature1
                subset.iloc[simplex, 1],  # feature2
                color=color,
                alpha=0.5
            )
plt.xlabel('Feature 1')  # replace with your actual feature name
plt.ylabel('Feature 2')  # replace with your actual feature name
plt.title('Cluster Visualization with Convex Hulls')
plt.legend()
plt.show()
```