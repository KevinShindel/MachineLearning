# Data Imputation

Find Missing Values on Databricks

| Tool |	How to use it |	Best for |
| --- | --- | --- |
| Data Profile | Run display(df), then select + > Data Profile above the results | 	A quick visual summary of every column, including the percentage of missing values |
| summary()	| display(df.summary("count")) shows the number of non-null values in each column| 	A fast numeric check in code  |
| Null counts with Spark | Count isNull() per column (see below) | 	An exact count you can use in later code, for example to choose columns to drop |
| Genie Code	| Ask: "Show the percentage of missing values in each column of telco_df, sorted from highest to lowest" | 	Generating the analysis code for you; always review the code before you run it |
| Data profiling in Unity Catalog | Catalog Explorer > table > Quality tab	 | Tracking missing values on a schedule for tables that refresh, as covered in Module 1 | 


### To count the missing values in every column with Spark:

```python
from pyspark.sql import functions as F

# Count the missing values in every column
missing_counts = telco_df.select([
    F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in telco_df.columns
])
display(missing_counts)

# The "count" row of summary() is the number of non-null values per column
display(telco_df.summary("count"))
```

## Warning: After data was imputed need add appropriate flag ( example: Mark Imputed Values: 0/1 ) to avoid data leakage in future analysis.

| ID	| Name | 	Age | 	Age_was_missing |
| --- | --- | --- | --- |
| 1	| Alice |	25.0 | 0 |
| 2	| Bob |	30.0 | 0 |
| **3**	| **Charlie** |	**28.0**	 | **1** |
| 4	| David |	28.0 | 0 |