"""
Healthcare Disease Prediction Using Apache Spark MLlib
Pima Indians Diabetes Dataset -> Imputer -> VectorAssembler -> StandardScaler -> Classifier

Run:  python diabetes_pipeline.py
"""
import os
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StructType, StructField, DoubleType, IntegerType
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    LogisticRegression, DecisionTreeClassifier, RandomForestClassifier)
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator, BinaryClassificationEvaluator)

SEED = 42
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "pima-indians-diabetes.data.csv")
OUT = os.path.join(BASE, "results")
os.makedirs(OUT, exist_ok=True)

spark = (SparkSession.builder.appName("DiabetesPredictionMLlib")
         .master("local[*]").config("spark.ui.showConsoleProgress", "false")
         .config("spark.sql.shuffle.partitions", "8").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# ---------------------------------------------------------------- 1. LOAD
schema = StructType([
    StructField("Pregnancies", IntegerType()),
    StructField("Glucose", DoubleType()),
    StructField("BloodPressure", DoubleType()),
    StructField("SkinThickness", DoubleType()),
    StructField("Insulin", DoubleType()),
    StructField("BMI", DoubleType()),
    StructField("DiabetesPedigreeFunction", DoubleType()),
    StructField("Age", IntegerType()),
    StructField("Outcome", IntegerType()),
])
df = spark.read.csv(DATA, header=False, schema=schema)
print("\n=== 1. DATA LOADED ===")
print("Rows:", df.count(), "| Columns:", len(df.columns))
df.printSchema()
df.show(5)

# ---------------------------------------------------------------- 2. PREPROCESS
# Target and features
LABEL = "Outcome"
FEATURES = [c for c in df.columns if c != LABEL]
print("Input features:", FEATURES)
print("Target class  :", LABEL, "(1 = diabetic, 0 = non-diabetic)")

print("\n=== 2a. CLASS BALANCE ===")
df.groupBy(LABEL).count().orderBy(LABEL).show()

# Physiologically impossible zeros (a person cannot have 0 glucose / BMI / BP ...)
ZERO_INVALID = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("=== 2b. INVALID VALUES (zeros that really mean 'missing') ===")
print("Pre-clean: nulls =", df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first().asDict())
zero_counts = df.select([F.sum((F.col(c) == 0).cast("int")).alias(c) for c in ZERO_INVALID]).first().asDict()
n = df.count()
for c, z in zero_counts.items():
    print(f"  {c:15s} zeros = {z:4d} ({100*z/n:5.1f}%)")

# Replace invalid zeros with null so Imputer can treat them as missing
for c in ZERO_INVALID:
    df = df.withColumn(c, F.when(F.col(c) == 0, None).otherwise(F.col(c)))

# ---------------------------------------------------------------- 3. SPLIT
# Split BEFORE imputing/scaling so medians & scaling stats come from training data only
# (prevents data leakage). Stratified 80/20 split to preserve class ratio.
fractions = {0: 0.8, 1: 0.8}
train = df.sampleBy(LABEL, fractions, seed=SEED)
test = df.subtract(train)
train.cache(); test.cache()
print("=== 3. TRAIN / TEST SPLIT (stratified 80/20) ===")
print("Train rows:", train.count(), "| Test rows:", test.count())

# ---------------------------------------------------------------- 4. PIPELINE
def make_pipeline(classifier):
    imputer = Imputer(inputCols=ZERO_INVALID,
                      outputCols=[f"{c}_imp" for c in ZERO_INVALID],
                      strategy="median")  # median is robust to skew (e.g. Insulin)
    assembler_inputs = [f"{c}_imp" if c in ZERO_INVALID else c for c in FEATURES]
    assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features",
                            withMean=True, withStd=True)
    return Pipeline(stages=[imputer, assembler, scaler, classifier])

models_cfg = {
    "Logistic Regression": LogisticRegression(
        labelCol=LABEL, featuresCol="features", maxIter=100, regParam=0.01),
    "Decision Tree": DecisionTreeClassifier(
        labelCol=LABEL, featuresCol="features", maxDepth=5, seed=SEED),
    "Random Forest": RandomForestClassifier(
        labelCol=LABEL, featuresCol="features", numTrees=100, maxDepth=7, seed=SEED),
}

# ---------------------------------------------------------------- 5-7. TRAIN & EVALUATE
mc = lambda m: MulticlassClassificationEvaluator(
    labelCol=LABEL, predictionCol="prediction", metricName=m)
auc_eval = BinaryClassificationEvaluator(labelCol=LABEL, metricName="areaUnderROC")

results, fitted = [], {}
print("\n=== 4-7. TRAINING AND EVALUATION ===")
for name, clf in models_cfg.items():
    model = make_pipeline(clf).fit(train)
    fitted[name] = model
    pred = model.transform(test)

    # Confusion matrix
    cm = {(r["Outcome"], int(r["prediction"])): r["count"]
          for r in pred.groupBy("Outcome", "prediction").count().collect()}
    tp, tn = cm.get((1, 1), 0), cm.get((0, 0), 0)
    fp, fn = cm.get((0, 1), 0), cm.get((1, 0), 0)
    pos_prec = tp / (tp + fp) if tp + fp else 0.0
    pos_rec = tp / (tp + fn) if tp + fn else 0.0
    pos_f1 = 2 * pos_prec * pos_rec / (pos_prec + pos_rec) if pos_prec + pos_rec else 0.0

    row = {
        "Model": name,
        "Accuracy": mc("accuracy").evaluate(pred),
        "Precision (weighted)": mc("weightedPrecision").evaluate(pred),
        "Recall (weighted)": mc("weightedRecall").evaluate(pred),
        "F1 (weighted)": mc("f1").evaluate(pred),
        "Precision (diabetic)": pos_prec,
        "Recall (diabetic)": pos_rec,
        "F1 (diabetic)": pos_f1,
        "AUC-ROC": auc_eval.evaluate(pred),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    }
    results.append(row)
    print(f"\n--- {name} ---")
    print(f"Confusion matrix  TN={tn} FP={fp} FN={fn} TP={tp}")
    for k in ["Accuracy", "Precision (weighted)", "Recall (weighted)", "F1 (weighted)",
              "Precision (diabetic)", "Recall (diabetic)", "F1 (diabetic)", "AUC-ROC"]:
        print(f"  {k:22s}: {row[k]:.4f}")

# ---------------------------------------------------------------- 8. COMPARE
import pandas as pd
res = pd.DataFrame(results)
res.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False)
show_cols = ["Model", "Accuracy", "Precision (weighted)", "Recall (weighted)",
             "F1 (weighted)", "Recall (diabetic)", "AUC-ROC"]
print("\n=== 8. PERFORMANCE COMPARISON (test set) ===")
print(res[show_cols].round(4).to_string(index=False))

# ---------------------------------------------------------------- 8b. 5-FOLD CV (robustness)
# The hold-out set is small (~120 rows), so one split is noisy. 5-fold cross-validation on the
# full dataset (the whole pipeline is re-fit inside each fold -> no leakage) gives a steadier ranking.
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
print("\n=== 8b. 5-FOLD CROSS-VALIDATION (mean over folds, full dataset) ===")
cv_rows = []
for name, clf in models_cfg.items():
    row = {"Model": name}
    for label, ev in [("CV Accuracy", mc("accuracy")), ("CV F1 (weighted)", mc("f1")), ("CV AUC-ROC", auc_eval)]:
        cv = CrossValidator(estimator=make_pipeline(clf), estimatorParamMaps=ParamGridBuilder().build(),
                            evaluator=ev, numFolds=5, seed=SEED)
        row[label] = cv.fit(df).avgMetrics[0]
    cv_rows.append(row)
cv_df = pd.DataFrame(cv_rows)
cv_df.to_csv(os.path.join(OUT, "cross_validation.csv"), index=False)
print(cv_df.round(4).to_string(index=False))

# ---------------------------------------------------------------- 9. BEST MODEL
# Selection rule: highest 5-fold CV weighted F1 (more reliable than one small hold-out split).
# The hold-out ranking is printed too, so both views are visible.
holdout_best = res.sort_values("F1 (weighted)", ascending=False).iloc[0]["Model"]
best_name = cv_df.sort_values("CV F1 (weighted)", ascending=False).iloc[0]["Model"]
b = res[res.Model == best_name].iloc[0]
print(f"\n=== 9. BEST MODEL: {best_name} ===")
print(f"Selected by highest 5-fold CV weighted F1. (Hold-out F1 alone ranks {holdout_best} first, "
      f"but the margin is within noise on a ~120-row test set.)")
print(f"{best_name} hold-out: F1={b['F1 (weighted)']:.4f}  Acc={b['Accuracy']:.4f}  AUC={b['AUC-ROC']:.4f}")
best_model = fitted[best_name]
best_model.write().overwrite().save(os.path.join(OUT, "best_model"))

# Feature importance (tree models) / coefficients (LR)
final = best_model.stages[-1]
print("\nFeature influence in best model:")
if hasattr(final, "featureImportances"):
    for f, v in sorted(zip(FEATURES, final.featureImportances.toArray()), key=lambda x: -x[1]):
        print(f"  {f:26s} {v:.4f}")
else:
    for f, v in sorted(zip(FEATURES, final.coefficients.toArray()), key=lambda x: -abs(x[1])):
        print(f"  {f:26s} {v:+.4f}")

# ---------------------------------------------------------------- 10. NEW PATIENTS
# Zeros in invalid columns are treated as missing, exactly as for training data.
new_rows = [
    # Preg, Glu, BP, Skin, Ins, BMI, DPF, Age
    (1,  85.0, 66.0, 29.0,  0.0, 26.6, 0.351, 31),   # Patient A: healthy-looking profile
    (8, 183.0, 64.0,  0.0,  0.0, 23.3, 0.672, 32),   # Patient B: very high glucose
    (2, 120.0, 70.0, 30.0, 90.0, 28.0, 0.300, 35),   # Patient C: borderline
    (5, 166.0, 72.0, 19.0, 175.0, 25.8, 0.587, 51),  # Patient D: high glucose, older
    (0, 100.0, 80.0, 25.0, 85.0, 22.5, 0.200, 24),   # Patient E: young, normal values
    (3, 150.0, 78.0, 35.0, 200.0, 38.5, 0.900, 45),  # Patient F: high BMI + glucose
]
ids = ["A", "B", "C", "D", "E", "F"]
new_df = spark.createDataFrame(
    [(i,) + r for i, r in zip(ids, new_rows)],
    ["PatientID"] + FEATURES)
for c in ZERO_INVALID:
    new_df = new_df.withColumn(c, F.when(F.col(c) == 0, None).otherwise(F.col(c)))

print("\n=== 10. PREDICTIONS FOR NEW PATIENT RECORDS (best model) ===")
np_pred = best_model.transform(new_df)
from pyspark.ml.functions import vector_to_array
np_out = (np_pred.withColumn("prob_diabetic", F.round(vector_to_array("probability")[1], 4))
          .withColumn("Predicted_Status",
                      F.when(F.col("prediction") == 1, "Diabetic").otherwise("Non-Diabetic"))
          .select("PatientID", *FEATURES, "prob_diabetic", "Predicted_Status")
          .orderBy("PatientID"))
np_out.show(truncate=False)
np_out.toPandas().to_csv(os.path.join(OUT, "new_patient_predictions.csv"), index=False)

# All three models on the new patients (for comparison)
print("Predictions from all three models:")
allp = {n: {r["PatientID"]: int(r["prediction"]) for r in m.transform(new_df).select("PatientID", "prediction").collect()}
        for n, m in fitted.items()}
print(pd.DataFrame(allp).sort_index().replace({1: "Diabetic", 0: "Non-Diabetic"}).to_string())

spark.stop()
