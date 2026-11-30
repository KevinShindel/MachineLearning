## Query Optimization with Catalyst

```python

df.explain()                   # physical plan
df.explain("formatted")        # readable plan with operator details
df.explain("extended")         # logical and physical plans
```

## The Monitoring Toolkit

Every optimization claim should be verified with a measurement. Your toolkit on Databricks:

| Tool                               | What it tells you                                          | 
|------------------------------------|------------------------------------------------------------| 
| Spark UI - Jobs / Stages           | 	Where time goes; shuffle read/write; spill; task skew      |
| Spark UI - SQL / DataFrame         | 	Executed plans with per-operator rows and timing           | 
| Spark UI - Storage                 | 	What is cached and how much memory it holds                | 
| Spark UI - Executors               | 	Resource usage, GC time, failed tasks per executor         | 
| explain()	                          | The plan before execution: join strategies, pushed filters | 
| DESCRIBE DETAIL / DESCRIBE HISTORY | 	Table file layout and operation metrics                    | 
| Structured logging (Spark 4)       | 	JSON driver and executor logs, queryable with Spark itself |



## Inspect Partitions

```python
from pyspark.sql import functions as F
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

transactions_df = spark.read.table('samples.bakehouse.sales_transactions')

num_partitions = (
    transactions_df.select(F.spark_partition_id().alias('partition_id'))
    .distinct()
    .count()
)

print(f'Initial partitions: {num_partitions}')

# narrow transforming partitions

high_value_df = transactions_df.filter(F.col('totalPrice') >=100 )

num_partitions = (
    high_value_df.select(F.spark_partition_id().alias('partition_id'))
    .distinct()
    .count()
)

print(f'narrow partitions: {num_partitions}')

# repartition performs wide transformation or Full Shuffle

repartitioned_df = high_value_df.repartition(8)

num_partitions = (
    repartitioned_df.select(F.spark_partition_id().alias('partition_id'))
    .distinct()
    .count()
)

print(f'repartition partitions: {num_partitions}')
```