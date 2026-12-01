# Feature Selection

- Improve model performance
- Create faster and cost-effective models
- Facilitate understanding of prediction


## Feature Selection Methods

Description: Select features based on the intrinsic characteristics of the data, ignoring their

The typical workflow of filter methods involves:
+ Ranking features based on some criteria.
+ Selecting high-ranking features.
+ This can be achieved by using: statistical tests like ANOVA, chi-square, or correlation, among others


Advantages:
• They easily scale to very high-dimensional datasets.
• They are computationally simple and fast.
• They are independent of the machine learning algorithm.

Disadvantages:
- Do not capture feature interactions
- Do not capture interaction between features and model

Using cases:
+ Filter methods based on statistical tests are commonly used in bioinformatics to discriminate among genes or drugs, or in experiments that involve thousands of features, because of their ability to scale well to high-dimensional data.
+ Removing constant,low variance,and duplicated features is a common first step in most datascience
projects with high-dimensional data sets.

<hr />

## Wrapper methods

Description: Wrap the search around a predictive model.

Workflow:
- 

Advantages: 
+ They consider the interaction between features.
+ They consider the interaction between features and predictive model.

Disadvantages:
 + The computational cost
 + The stop criteria can be arbitrary
 + The selected feature subset is optimal for a specific machine learning model



## Embedded Methods


Description: The selection procedure in the training or induction of the predictive
model, provided the optimization process has a way to discriminate among the features.

Workflow:
• Training a machine learning model
• Deriving feature importance
• Selecting the top ranking feature

Advantages:
+ They consider the interaction between features
+ They consider the interaction between features and the predictive model
+ They are less computationally intensive than wrapper methods

Disadvantages:
- Not possible for every machine learning model