# Healthcare Disease Prediction Using Apache Spark MLlib

Predicts whether a patient has diabetes from 8 medical attributes using a Spark MLlib pipeline
(Logistic Regression, Decision Tree, Random Forest).

## Dataset
Pima Indians Diabetes Dataset - 768 patients, 8 features, binary target `Outcome` (1 = diabetic).
- Original source: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
  (also on Kaggle / UCI, originally from the National Institute of Diabetes and Digestive and Kidney Diseases)
- Local copy: `data/pima-indians-diabetes.data.csv` (~23 KB)

## How to run
```bash
pip install -r requirements.txt
python diabetes_pipeline.py
```
Outputs go to `results/`: `model_comparison.csv`, `cross_validation.csv`, `new_patient_predictions.csv`,
`run_output.txt` (full log) and `best_model/` (saved PipelineModel).

## Pipeline
`CSV -> Spark DataFrame -> stratified 80/20 split -> Imputer(median) -> VectorAssembler -> StandardScaler -> Classifier`

| Step | Detail |
|---|---|
| Invalid values | Zeros in Glucose, BloodPressure, SkinThickness, Insulin, BMI are physiologically impossible -> set to null (Insulin 48.7%, SkinThickness 29.6%, BP 4.6%, BMI 1.4%, Glucose 0.7%) |
| Missing handling | `Imputer` with **median** (robust to skew); fitted on training data only |
| Features / target | 8 features -> `Outcome` |
| Assembly / scaling | `VectorAssembler`, then `StandardScaler(withMean, withStd)` |
| Split | Stratified 80/20 (`sampleBy`, seed 42) done *before* imputing/scaling to avoid data leakage |
| Models | LogisticRegression (regParam 0.01), DecisionTree (maxDepth 5), RandomForest (100 trees, depth 7) |
| Extra check | 5-fold cross-validation on the full data, because the test set is only ~120 rows |

## Results (hold-out test set + 5-fold CV)
See `results/run_output.txt` for the exact numbers produced by the last run.

## Interpretation
- All three models land at roughly 72-77% accuracy, typical for this small, noisy dataset.
- Hold-out differences (about 1-2 points) are within noise for ~120 test rows, so the best model is chosen by
  5-fold CV weighted F1: **Logistic Regression** (also the best or near-best AUC-ROC in both views).
- The Decision Tree has the weakest AUC-ROC (it gives coarse probabilities); Random Forest has the best hold-out AUC
  but did not beat Logistic Regression in CV.
- **Glucose** is the dominant predictor, followed by BMI, Pregnancies, Age.
- Recall for the diabetic class is only ~52-61%: roughly 4 in 10 diabetic patients are missed. In a screening
  setting, missing cases is costly, so the decision threshold should be lowered or class weights used.
- Data is limited (768 rows, one population, many imputed values): this is a teaching model, not a clinical tool.

## How Spark MLlib supports distributed ML and scalable processing
1. **Distributed DataFrames/RDDs**: data is split into partitions processed in parallel across executors;
   the same code runs on a laptop (`local[*]`) or a cluster (YARN, Kubernetes, Databricks) by changing the master.
2. **Parallel algorithms**: Random Forest trains trees across partitions; Logistic Regression computes gradients
   on each partition and aggregates them (`treeAggregate`); Decision Trees compute split statistics per partition.
3. **Pipeline API**: `Imputer -> VectorAssembler -> StandardScaler -> Classifier` is one reusable, savable object, so
   identical preprocessing is applied in training and prediction.
4. **In-memory computation and lazy evaluation**: caching avoids re-reading data across iterative algorithms, and
   the Catalyst optimizer plans the DAG efficiently.
5. **Fault tolerance**: lineage lets Spark recompute lost partitions automatically.
6. **Built-in tooling**: evaluators, `CrossValidator`/`TrainValidationSplit`, and model persistence work at scale.
