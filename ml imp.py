import os import sys import argparse import logging import json import math
from datetime import datetime
from typing import Dict, Any, Tuple, List


import joblib import numpy as np import pandas as pd
import matplotlib.pyplot as plt


from sklearn.model_selection import ( train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV, GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer from sklearn.preprocessing import (
StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer, PolynomialFeatures
)
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
 
from sklearn.metrics import (
accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, roc_curve, precision_recall_curve, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV


# Optional packages try:
import xgboost as xgb XGBOOST_AVAILABLE = True
except Exception:
XGBOOST_AVAILABLE = False


try:
import lightgbm as lgb LIGHTGBM_AVAILABLE = True
except Exception:
LIGHTGBM_AVAILABLE = False


try:
from imblearn.over_sampling import SMOTE IMBLEARN_AVAILABLE = True
except Exception:
IMBLEARN_AVAILABLE = False


try:
import shap SHAP_AVAILABLE = True
except Exception: SHAP_AVAILABLE = False
 
try:
from lime import lime_tabular LIME_AVAILABLE = True
except Exception:
LIME_AVAILABLE = False


try:
import streamlit as st STREAMLIT_AVAILABLE = True
except Exception:
STREAMLIT_AVAILABLE = False


# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s") logger = logging.getLogger("diabetes-full-suite")

# Constants and folders RANDOM_STATE = 42
OUT_ROOT = "diabetes_artifacts"
MODELS_DIR = os.path.join(OUT_ROOT, "models") REPORTS_DIR = os.path.join(OUT_ROOT, "reports") PLOTS_DIR = os.path.join(OUT_ROOT, "plots") DATA_DIR = os.path.join(OUT_ROOT, "data_versions") os.makedirs(MODELS_DIR, exist_ok=True) os.makedirs(REPORTS_DIR, exist_ok=True) os.makedirs(PLOTS_DIR, exist_ok=True) os.makedirs(DATA_DIR, exist_ok=True)

# PIMA domain-specific columns where zero likely means missing
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def now_tag():
return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(obj, path):
 
with open(path, "w", encoding="utf-8") as f: json.dump(obj, f, indent=2)

def load_csv(path):
df = pd.read_csv(path) return df

def version_and_save_data(df: pd.DataFrame, source_path: str): tag = now_tag()
base = os.path.basename(source_path)
vpath = os.path.join(DATA_DIR, f"{tag}_{base}") df.to_csv(vpath, index=False)
logger.info(f"Saved data version to {vpath}") return vpath

def basic_checks(df: pd.DataFrame):
logger.info("Data columns: %s", df.columns.tolist()) logger.info("Shape: %s", df.shape)
nulls = df.isnull().sum()
logger.info("Missing values per column:\n%s", nulls.to_string()) if "Outcome" not in df.columns:
raise ValueError("Dataset must contain 'Outcome' column with labels (0/1).")


def replace_zeros(df: pd.DataFrame): df = df.copy()
for c in ZERO_AS_MISSING: if c in df.columns:
zeros = (df[c] == 0).sum() if zeros > 0:
logger.info("Replacing %d zeros with NaN in column %s", zeros, c) df.loc[df[c] == 0, c] = np.nan
return df


def impute_and_scale(X: pd.DataFrame, strategy="median", scaler="standard"): imputer = SimpleImputer(strategy=strategy)
X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
 
if scaler == "standard": sc = StandardScaler()
elif scaler == "minmax": sc = MinMaxScaler()
elif scaler == "robust": sc = RobustScaler()
else:
sc = StandardScaler()
X_scaled = pd.DataFrame(sc.fit_transform(X_imp), columns=X.columns) return X_scaled, imputer, sc

def remove_outliers_iqr(df: pd.DataFrame, factor=1.5): df = df.copy()
numeric = df.select_dtypes(include=[np.number]).columns.tolist() for col in numeric:
q1 = df[col].quantile(0.25) q3 = df[col].quantile(0.75) iqr = q3 - q1
low = q1 - factor * iqr high = q3 + factor * iqr before = df.shape[0]
df = df[(df[col] >= low) & (df[col] <= high)] after = df.shape[0]
if before != after:
logger.debug("Removed %d outliers from %s", before - after, col) return df

def add_polynomial_features(X: pd.DataFrame, degree=2, include_bias=False):
pf = PolynomialFeatures(degree=degree, include_bias=include_bias, interaction_only=False) arr = pf.fit_transform(X)
cols = pf.get_feature_names_out(X.columns) return pd.DataFrame(arr, columns=cols)

def train_basic_models(X_train, y_train) -> Dict[str, Any]: models = {}
 
models['LogisticRegression'] = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE) models['RandomForest'] = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE) models['SVM'] = SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE)
models['KNN'] = KNeighborsClassifier(n_neighbors=5) models['NaiveBayes'] = GaussianNB()
if XGBOOST_AVAILABLE:
models['XGBoost'] = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=RANDOM_STATE)
if LIGHTGBM_AVAILABLE:
models['LightGBM'] = lgb.LGBMClassifier(random_state=RANDOM_STATE)


trained = {}
for name, m in models.items(): logger.info("Training %s...", name) m.fit(X_train, y_train) trained[name] = m
return trained


def evaluate_predictions(y_true, y_pred, y_proba=None) -> Dict[str, Any]: metrics = {
"accuracy": float(accuracy_score(y_true, y_pred)),
"precision": float(precision_score(y_true, y_pred, zero_division=0)), "recall": float(recall_score(y_true, y_pred, zero_division=0)),
"f1": float(f1_score(y_true, y_pred, zero_division=0)),
}
if y_proba is not None: try:
metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba)) metrics["avg_precision"] = float(average_precision_score(y_true, y_proba))
except Exception: metrics["roc_auc"] = None metrics["avg_precision"] = None
else:
metrics["roc_auc"] = None metrics["avg_precision"] = None
metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
 
return metrics


def plot_and_save_roc(y_test, y_proba_dict: Dict[str, np.ndarray], outpath): plt.figure(figsize=(8,6))
for name, proba in y_proba_dict.items(): if proba is None:
continue
fpr, tpr, _ = roc_curve(y_test, proba) auc = roc_auc_score(y_test, proba)
plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate") plt.ylabel("True Positive Rate") plt.title("ROC Curves") plt.legend(loc="lower right") plt.tight_layout() plt.savefig(outpath)
plt.close()
logger.info("Saved ROC plot to %s", outpath)


def plot_and_save_pr(y_test, y_proba_dict, outpath): plt.figure(figsize=(8,6))
for name, proba in y_proba_dict.items(): if proba is None:
continue
precision, recall, _ = precision_recall_curve(y_test, proba) ap = average_precision_score(y_test, proba) plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
plt.xlabel("Recall") plt.ylabel("Precision") plt.title("Precision-Recall Curves") plt.legend(loc="lower left") plt.tight_layout() plt.savefig(outpath)
plt.close()
logger.info("Saved PR plot to %s", outpath)
 
def save_models(models: Dict[str, Any], prefix): saved = {}
for name, model in models.items():
path = os.path.join(MODELS_DIR, f"{prefix}_{name}.joblib") joblib.dump(model, path)
saved[name] = path
logger.info("Saved model %s to %s", name, path) return saved

def stacking_ensemble(base_models: Dict[str, Any], final_estimator=None): estimators = []
for name, m in base_models.items(): estimators.append((name, m))
if final_estimator is None:
final_estimator = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
stack = StackingClassifier(estimators=estimators, final_estimator=final_estimator, cv=5, n_jobs=-1, passthrough=False)
return stack


def randomized_hyperparam_search(estimator, param_dist, X, y, n_iter=30, cv=4, scoring='roc_auc'): rnd = RandomizedSearchCV(estimator, param_distributions=param_dist, n_iter=n_iter, cv=cv,
scoring=scoring, random_state=RANDOM_STATE, n_jobs=-1, verbose=1) rnd.fit(X, y)
return rnd.best_estimator_, rnd.best_params_, rnd.best_score_


def grid_search(estimator, param_grid, X, y, cv=4, scoring='roc_auc'):
grid = GridSearchCV(estimator, param_grid=param_grid, cv=cv, scoring=scoring, n_jobs=-1, verbose=1) grid.fit(X, y)
return grid.best_estimator_, grid.best_params_, grid.best_score_


def calibrate_model(estimator, X_train, y_train, method='sigmoid'): calib = CalibratedClassifierCV(estimator, method=method, cv=3) calib.fit(X_train, y_train)
return calib
 
def compute_feature_importance(model, feature_names): if hasattr(model, "feature_importances_"):
importances = model.feature_importances_
df = pd.Series(importances, index=feature_names).sort_values(ascending=False) return df
elif hasattr(model, "coef_"): coef = model.coef_.ravel()
df = pd.Series(coef, index=feature_names).sort_values(key=abs, ascending=False) return df
else:
return None


def shap_explain_model(model, X_sample: pd.DataFrame, feature_names: List[str], outpath_prefix: str): if not SHAP_AVAILABLE:
logger.warning("SHAP not available; skipping SHAP explanations") return None
try:
explainer = shap.Explainer(model.predict_proba if hasattr(model, "predict_proba") else model.predict, X_sample)
sv = explainer(X_sample) # summary plot
out_path = os.path.join(PLOTS_DIR, f"{outpath_prefix}_shap_summary.png") plt.figure(figsize=(8,6))
shap.summary_plot(sv, X_sample, show=False) plt.tight_layout()
plt.savefig(out_path) plt.close()
logger.info("Saved SHAP summary to %s", out_path) return out_path
except Exception as e:
logger.exception("SHAP explanation failed: %s", e) return None

def lime_explain(model, X_train, X_row, feature_names, outpath_prefix): if not LIME_AVAILABLE:
logger.warning("LIME not available; skipping LIME explanations")
 
return None try:
explainer = lime_tabular.LimeTabularExplainer(training_data=np.array(X_train), feature_names=feature_names,
class_names=["Non-Diabetic", "Diabetic"], mode='classification')
exp = explainer.explain_instance(X_row.values.ravel(), model.predict_proba, num_features=min(10, len(feature_names)))
out_path = os.path.join(PLOTS_DIR, f"{outpath_prefix}_lime.txt") with open(out_path, "w", encoding="utf-8") as f:
f.write(exp.as_list().  str ())
logger.info("Saved LIME explanation to %s", out_path) return out_path
except Exception as e:
logger.exception("LIME explanation failed: %s", e) return None

# Functions to auto-generate auxiliary files for the repo def write_requirements(path):
reqs = [
"numpy",
"pandas", "scikit-learn", "matplotlib", "joblib"
]
if XGBOOST_AVAILABLE:
reqs.append("xgboost")
if LIGHTGBM_AVAILABLE:
reqs.append("lightgbm")
if IMBLEARN_AVAILABLE:
reqs.append("imbalanced-learn") if SHAP_AVAILABLE:
reqs.append("shap") if LIME_AVAILABLE:
reqs.append("lime")
if STREAMLIT_AVAILABLE:
 
reqs.append("streamlit")
with open(path, "w", encoding="utf-8") as f: f.write("\n".join(reqs))
logger.info("Wrote requirements to %s", path)


def write_dockerfile(path):
content = f"""FROM python:3.10-slim WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -r requirements.txt EXPOSE 8501
CMD ["python", "diabetes_full_suite.py", "--data", "diabetes.csv", "--ui"] """
with open(path, "w", encoding="utf-8") as f: f.write(content)
logger.info("Wrote Dockerfile to %s", path)


def write_readme(path): content = """
# Diabetes Prediction System - Full Suite


This repository contains an expanded Diabetes Prediction System implemented in a single file
`diabetes_full_suite.py`.
It provides data preprocessing, multiple ML models, hyperparameter tuning, stacking ensemble, explainability, and a Streamlit UI.

Usage:
-	Train models and generate reports:
python diabetes_full_suite.py --data diabetes.csv


-	Launch the interactive Streamlit UI:
python diabetes_full_suite.py --data diabetes.csv --ui


See `requirements.txt` for dependencies. """
with open(path, "w", encoding="utf-8") as f:
 
f.write(content)
logger.info("Wrote README to %s", path)


def write_basic_tests(path): tests = '''import pandas as pd
from diabetes_full_suite import replace_zeros, impute_and_scale def test_replace_zeros():
df = pd.DataFrame({"Glucose":[0,100],"BMI":[0,25],"Outcome":[0,1]}) df2 = replace_zeros(df)
assert df2["Glucose"].isnull().sum() == 1 assert df2["BMI"].isnull().sum() == 1
def test_impute_scale():
df = pd.DataFrame({"A":[1,2,np.nan],"B":[4,5,6]}) Xs, imp, sc = impute_and_scale(df)
assert not Xs.isnull().any().any()
 
'''
 


with open(path, "w", encoding="utf-8") as f: f.write(tests)
logger.info("Wrote basic tests to %s", path)
 


# Main flow
def run_full_pipeline( data_path, use_smote=False, remove_outliers=False, poly_degree=None, select_k=None, tune=False, calibrate=False, explain=False, ui=False
):
df = load_csv(data_path) basic_checks(df)
vpath = version_and_save_data(df, data_path)
 
df = replace_zeros(df)


if remove_outliers:
df = remove_outliers_iqr(df)


# Separate X and y
X = df.drop(columns=["Outcome"]) y = df["Outcome"]

# Optional polynomial features
if poly_degree is not None and poly_degree > 1:
logger.info("Adding polynomial features degree=%d", poly_degree) X = add_polynomial_features(X, degree=poly_degree)
feature_names = X.columns.tolist()


# Impute + scale
X_pre, imputer, scaler = impute_and_scale(X, strategy="median", scaler="standard")


# Optionally apply feature selection
if select_k is not None and select_k < X_pre.shape[1]: logger.info("Selecting top %d features via ANOVA F-test", select_k) selector = SelectKBest(score_func=f_classif, k=select_k) selector.fit(X_pre, y)
mask = selector.get_support()
selected_cols = [c for c, m in zip(X_pre.columns, mask) if m] X_pre = X_pre[selected_cols]
feature_names = selected_cols


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_pre, y, stratify=y, test_size=0.2, random_state=RANDOM_STATE)

# Optional SMOTE if use_smote:
if not IMBLEARN_AVAILABLE:
logger.warning("imbalanced-learn not installed; skipping SMOTE")
 
else:
logger.info("Applying SMOTE to training set") sm = SMOTE(random_state=RANDOM_STATE)
X_train, y_train = sm.fit_resample(X_train, y_train)


# Train baseline models
trained_models = train_basic_models(X_train, y_train)


# Optionally hyperparameter tune RandomForest and XGBoost/LightGBM if tune:
logger.info("Starting hyperparameter tuning for RandomForest") rf = RandomForestClassifier(random_state=RANDOM_STATE) param_dist_rf = {
"n_estimators": [100, 200, 300],
"max_depth": [None, 6, 10, 15],
"min_samples_split": [2, 5, 10]
}
best_rf, best_params_rf, best_score_rf = randomized_hyperparam_search(rf, param_dist_rf, X_train, y_train, n_iter=20)
trained_models['RandomForest_Tuned'] = best_rf logger.info("RandomForest tuned best score: %s", best_score_rf) if XGBOOST_AVAILABLE:
logger.info("Tuning XGBoost")
xgb_clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=RANDOM_STATE)
param_dist_xgb = { "n_estimators": [100,200],
"max_depth": [3,6,10],
"learning_rate": [0.01,0.05,0.1]
}
best_xgb, best_params_xgb, best_score_xgb = randomized_hyperparam_search(xgb_clf, param_dist_xgb, X_train, y_train, n_iter=15)
trained_models['XGBoost_Tuned'] = best_xgb if LIGHTGBM_AVAILABLE:
logger.info("Tuning LightGBM")
lgb_clf = lgb.LGBMClassifier(random_state=RANDOM_STATE)
 
param_dist_lgb = { "n_estimators":[100,200], "num_leaves":[31,50], "learning_rate":[0.01,0.05,0.1]
}
best_lgb, best_params_lgb, best_score_lgb = randomized_hyperparam_search(lgb_clf, param_dist_lgb, X_train, y_train, n_iter=15)
trained_models['LightGBM_Tuned'] = best_lgb


# Build stacking ensemble from top base models # pick a subset of trained_models by name order
base_names = ['LogisticRegression', 'RandomForest', 'SVM', 'KNN', 'NaiveBayes'] base_models_for_stack = {name: trained_models[name] for name in base_names if name in
trained_models}
if XGBOOST_AVAILABLE and 'XGBoost' in trained_models: base_models_for_stack['XGBoost'] = trained_models['XGBoost']
if LIGHTGBM_AVAILABLE and 'LightGBM' in trained_models: base_models_for_stack['LightGBM'] = trained_models['LightGBM']

logger.info("Creating stacking ensemble")
stack = stacking_ensemble(base_models_for_stack, final_estimator=LogisticRegression(max_iter=2000)) logger.info("Training stacking ensemble")
stack.fit(X_train, y_train) trained_models['Stacking'] = stack

# Optional calibration if calibrate:
logger.info("Calibrating top models") for name in list(trained_models.keys()):
try:
trained_models[f"{name}_Calib"] = calibrate_model(trained_models[name], X_train, y_train) except Exception as e:
logger.warning("Calibration failed for %s: %s", name, str(e))


# Evaluate all models on test set results = {}
 
proba_dict = {}
for name, model in trained_models.items(): y_pred = model.predict(X_test)
y_proba = None try:
y_proba = model.predict_proba(X_test)[:,1] except Exception:
try:
dec = model.decision_function(X_test) y_proba = 1/(1+np.exp(-dec))
except Exception: y_proba = None
metrics = evaluate_predictions(y_test, y_pred, y_proba) results[name] = metrics
proba_dict[name] = y_proba


# Save performance table perf_rows = []
for name, m in results.items(): perf_rows.append({
"Model": name,
"Accuracy": round(m["accuracy"]*100, 2),
"Precision": round(m["precision"]*100, 2),
"Recall": round(m["recall"]*100, 2),
"F1": round(m["f1"]*100, 2),
"ROC_AUC": round(m["roc_auc"]*100, 2) if m["roc_auc"] is not None else None,
"AvgPrecision": round(m["avg_precision"]*100, 2) if m.get("avg_precision") is not None else None
})
perf_df = pd.DataFrame(perf_rows).sort_values(by="Accuracy", ascending=False) perf_csv = os.path.join(REPORTS_DIR, f"performance_{now_tag()}.csv") perf_md = os.path.join(REPORTS_DIR, f"performance_{now_tag()}.md") perf_df.to_csv(perf_csv, index=False)
with open(perf_md, "w", encoding="utf-8") as f: f.write(perf_df.to_markdown(index=False))
logger.info("Saved performance CSV to %s and Markdown to %s", perf_csv, perf_md)
 
# Save models
saved_models = save_models(trained_models, prefix=now_tag())


# Save ROC & PR plots
roc_path = os.path.join(PLOTS_DIR, f"roc_{now_tag()}.png") plot_and_save_roc(y_test, proba_dict, roc_path)
pr_path = os.path.join(PLOTS_DIR, f"pr_{now_tag()}.png") plot_and_save_pr(y_test, proba_dict, pr_path)

# Feature importance for RandomForest or tree-based best fi = None
if 'RandomForest' in trained_models:
fi = compute_feature_importance(trained_models['RandomForest'], feature_names) if fi is not None:
fi_path = os.path.join(PLOTS_DIR, f"feature_importances_{now_tag()}.png") plt.figure(figsize=(8,6))
fi.head(20).plot(kind='bar')
plt.title("Feature Importances (Random Forest)") plt.tight_layout()
plt.savefig(fi_path) plt.close()
logger.info("Saved feature importance plot to %s", fi_path)


# Explainability explain_paths = {} if explain:
try:
sample = X_test.sample(n=min(100, len(X_test)), random_state=RANDOM_STATE) # explain best model by ROC-AUC
best_model_name = max(results.items(), key=lambda kv: (kv[1]['roc_auc'] or 0))[0] explain_paths['best_model'] = best_model_name
shap_path = shap_explain_model(trained_models[best_model_name], sample, feature_names, f"shap_{best_model_name}_{now_tag()}")
explain_paths['shap'] = shap_path # LIME for single row
if LIME_AVAILABLE:
 
row = X_test.iloc[[0]]
lime_path = lime_explain(trained_models[best_model_name], X_train, row, feature_names, f"lime_{best_model_name}_{now_tag()}")
explain_paths['lime'] = lime_path except Exception as e:
logger.exception("Explainability failed: %s", e)


# Save a summary JSON for report insertion summary = {
"timestamp": now_tag(), "data_version": vpath, "num_samples": int(df.shape[0]),
"num_features": int(X_pre.shape[1]) if 'X_pre' in locals() else int(X.shape[1]), "models_trained": list(trained_models.keys()),
"performance_csv": perf_csv, "saved_models": saved_models,
"plots": {"roc": roc_path, "pr": pr_path}, "explainability": explain_paths
}
summary_path = os.path.join(REPORTS_DIR, f"summary_{now_tag()}.json") save_json(summary, summary_path)
logger.info("Saved summary to %s", summary_path)


# Write helper files
write_requirements(os.path.join(OUT_ROOT, "requirements.txt")) write_dockerfile(os.path.join(OUT_ROOT, "Dockerfile")) write_readme(os.path.join(OUT_ROOT, "README.md")) write_basic_tests(os.path.join(OUT_ROOT, "test_basic.py"))

# Optionally run Streamlit UI if ui:
if not STREAMLIT_AVAILABLE:
logger.error("Streamlit not installed; cannot launch UI") else:
run_streamlit_app(saved_models, feature_names)
 
return summary


def run_streamlit_app(saved_models: Dict[str, str], feature_names: List[str]): if not STREAMLIT_AVAILABLE:
logger.error("Streamlit not available") return
st.title("Diabetes Prediction System - UI")
st.markdown("Choose a saved model and input patient features to get a prediction.") model_choice = st.selectbox("Model", list(saved_models.keys()))
defaults =
{"Pregnancies":1,"Glucose":120,"BloodPressure":70,"SkinThickness":20,"Insulin":79,"BMI":32.0,"DiabetesPe digreeFunction":0.5,"Age":33}
inputs = {}
for feat in feature_names:
d = defaults.get(feat, 0.0)
inputs[feat] = st.number_input(feat, value=float(d)) if st.button("Predict"):
model = joblib.load(saved_models[model_choice]) X_new = pd.DataFrame([inputs])[feature_names] for col in ZERO_AS_MISSING:
if col in X_new.columns:
X_new[col] = X_new[col].replace(0, np.nan)
# Try impute and scale: model pipelines may already include preprocessing; if not, we proceed naive try:
proba = model.predict_proba(X_new)[0][1] except Exception:
try:
dec = model.decision_function(X_new)[0] proba = 1/(1+math.exp(-dec))
except Exception: proba = None
pred = model.predict(X_new)[0]
st.write(f"Prediction: **{'Diabetic' if pred==1 else 'Non-Diabetic'}**") if proba is not None:
st.write(f"Probability of diabetes: **{proba*100:.2f}%**")
 
def parse_args():
parser = argparse.ArgumentParser(description="Diabetes Full Suite") parser.add_argument("--data", "-d", required=True, help="Path to PIMA diabetes CSV")
parser.add_argument("--use_smote", action="store_true", help="Use SMOTE for imbalance") parser.add_argument("--remove_outliers", action="store_true", help="Remove outliers via IQR") parser.add_argument("--poly_degree", type=int, default=None, help="Add polynomial features (degree)") parser.add_argument("--select_k", type=int, default=None, help="Select top K features") parser.add_argument("--tune", action="store_true", help="Run hyperparameter tuning") parser.add_argument("--calibrate", action="store_true", help="Calibrate models")
parser.add_argument("--explain", action="store_true", help="Run SHAP/LIME explainability") parser.add_argument("--ui", action="store_true", help="Launch Streamlit UI after run")
return parser.parse_args()


if  name	== " main ": args = parse_args()
logger.info("Starting full pipeline with args: %s", vars(args)) summary = run_full_pipeline(
data_path=args.data, use_smote=args.use_smote, remove_outliers=args.remove_outliers, poly_degree=args.poly_degree, select_k=args.select_k,
tune=args.tune, calibrate=args.calibrate, explain=args.explain, ui=args.ui
)
logger.info("Pipeline finished. Summary: %s", summary)
