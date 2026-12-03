## Five Key ML Needs Solved with Genie Code

| Capability	| What It Does |	Example Prompt |
| --- | ---  | ---  |
| Data Discovery	| Powerful search using lineage, description, code samples as signals |	"Help me find a table for investigating flight delays."|
| Exploratory Data Analysis| 	Ask for insights about a table	| "Do EDA on @flights and identify 5 interesting insights."| 
| Model Training	| Ideate what is needed for robust ML	| "Build a predictive model. Do you think we are ready or need more EDA?"| 
| Model Deployment	| Iterates on errors and integrates with other services	| "Register and deploy the model on an endpoint."| 
| Model Monitoring	| Creates datasets and charts automatically	| "Create a dashboard for evaluating model performance from @table(s)."|



## End-to-End Model Development

#### Phase 1 - EDA 
- Step 1: Open a notebook, start the Genie Code assistant, and request exploration of the flights dataset.
- Step 2: Use Genie Code to perform EDA by profiling column types, generating summary statistics, distribution plots, and a correlogram.
- Step 3: Ask Genie Code if you are ready to build a predictive model or if more EDA is needed.
- Step 4: Review Genie Code's recommendations on data gaps (such as null handling, class imbalance, feature distributions) and suggested next steps.

#### Phase 2 - Training / Evaluating / HPO
- Step 1: Instruct Genie Code to build a classification model predicting flight delays using selected features.
- Step 2: Run pre-modeling checks with Genie Code, including null analysis, class balance, feature distributions, and a correlogram.
- Step 3: Train a LightGBM model with Optuna hyperparameter tuning, evaluate on a test set (ROC curve, metrics), and log all results to MLflow.

#### Phase 3 - Model Registration and Deployment
- Step 1: Request Genie Code to add checks and build a classification model predicting DEP_DEL15 with airline, origin, destination, and time features.
- Step 2: Let Genie Code iterate by adding dependencies, updating install cells, and running the workflow end-to-end.
- Step 3: Register the trained model to Unity Catalog and deploy a serving endpoint using Genie Code.

#### Phase 4 - Validation and Summary 
- Step 1: Confirm deployment completion—Genie Code reports the model is registered in Unity Catalog, the serving endpoint is live with scale-to-zero, and predictions are returned correctly for test samples.
- Step 2: Review important notes, such as the model's expectation for target-encoded numeric values for categorical features due to encoding applied outside the model during training.