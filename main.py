from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.svm import SVC
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings(
    "ignore",
    message="Skipping features without any observed values",
    category=UserWarning,
    module="sklearn.impute")
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from collections import Counter

# Paths / constants
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)
DATA_TRAIN = Path("data/train_genetic_disorders.csv")
DATA_TEST = Path("data/test_genetic_disorders.csv")
TARGET_PRIMARY = 'genetic_disorder_label'
TARGET_SECONDARY = 'disorder_subclass_label'
SEED = 42
WBC_LOW = 4.5
WBC_HIGH = 11.0


# ============================================================
# Helper functions
# ============================================================
def create_abnormal_flag(df):
    # Create a binary flag if WBC is outside the assumed normal range
    if "wbc_count_k_per_ul" in df.columns:
        is_abnormal = (df["wbc_count_k_per_ul"] < WBC_LOW) | (df["wbc_count_k_per_ul"] > WBC_HIGH)
        df["is_abnormal_wbc"] = is_abnormal.astype(int)
    else:
        df["is_abnormal_wbc"] = 0
    return df


# ============================================================
# Load data
# ============================================================

train_df = pd.read_csv(DATA_TRAIN)
test_df = pd.read_csv(DATA_TEST)

# Handle duplicate rows in train
num_dupes_train = train_df.duplicated().sum()
print(f"Duplicate rows in train before dropping: {num_dupes_train}")
if num_dupes_train > 0:
    train_df = train_df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {num_dupes_train} duplicate rows from train.")
else:
    print("No duplicate rows found in train.")

num_dupes_test = test_df.duplicated().sum()
print(f"Duplicate rows in test (not dropped): {num_dupes_test}")

n_train = train_df.shape[0]
print(f"Train set after dedupe: {train_df.shape}, Test set: {test_df.shape}")

combined_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)


# ============================================================
# Preprocessing - renaming columns
# ============================================================

# Rename columns for cleaner access
rename_columns_map = {
    "Patient Id": "patient_id",
    "Patient Age": "patient_age",
    "Genes in mother's side": "genes_mother_side",
    "Inherited from father": "genes_father_side",
    "Maternal gene": "maternal_gene",
    "Paternal gene": "paternal_gene",
    "Blood cell count (mcL)": "blood_cell_count",
    "Patient First Name": "patient_first_name",
    "Family Name": "family_name",
    "Father's name": "fathers_name",
    "Mother's age": "mother_age",
    "Father's age": "father_age",
    "Institute Name": "institute_name",
    "Location of Institute": "institute_location",
    "Status": "status",
    "Respiratory Rate (breaths/min)": "respiratory_rate",
    "Heart Rate (rates/min": "heart_rate",
    "Test 1": "test_1",
    "Test 2": "test_2",
    "Test 3": "test_3",
    "Test 4": "test_4",
    "Test 5": "test_5",
    "Parental consent": "parental_consent",
    "Follow-up": "follow_up",
    "Gender": "gender",
    "Birth asphyxia": "birth_asphyxia",
    "Autopsy shows birth defect (if applicable)": "autopsy_birth_defect",
    "Place of birth": "birth_place",
    "Folic acid details (peri-conceptional)": "folic_acid_periconceptional",
    "H/O serious maternal illness": "maternal_illness_history",
    "H/O radiation exposure (x-ray)": "radiation_exposure_history",
    "H/O substance abuse": "substance_abuse_history",
    "Assisted conception IVF/ART": "assisted_conception_ivf_art",
    "History of anomalies in previous pregnancies": "prev_pregnancy_anomalies_history",
    "No. of previous abortion": "num_prev_abortions",
    "Birth defects": "birth_defects",
    "White Blood cell count (thousand per microliter)": "wbc_count_k_per_ul",
    "Blood test result": "blood_test_result",
    "Symptom 1": "symptom_1",
    "Symptom 2": "symptom_2",
    "Symptom 3": "symptom_3",
    "Symptom 4": "symptom_4",
    "Symptom 5": "symptom_5",
    "Genetic Disorder": "genetic_disorder",
    "Disorder Subclass": "disorder_subclass",
}

# Apply safe renaming
existing_rename = {k: v for k, v in rename_columns_map.items() if k in combined_df.columns}
combined_df = combined_df.rename(columns=existing_rename)

print(f"Renamed {len(existing_rename)} columns for cleaner feature names.")

# ============================================================
# Exploratory Data Analysis
# ============================================================

# Use only the original train portion for EDA (no leakage from test)
eda_train = combined_df.iloc[:n_train].copy()

# Class distribution — Genetic Disorder (parent label)
if "Genetic Disorder" in train_df.columns:
    plt.figure(figsize=(8, 4))
    train_df["Genetic Disorder"].value_counts(dropna=False).plot(kind="bar")
    plt.title("Class Distribution — Genetic Disorder (train)")
    plt.xlabel("Disorder")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
elif "genetic_disorder" in eda_train.columns:
    plt.figure(figsize=(8, 4))
    eda_train["genetic_disorder"].value_counts(dropna=False).plot(kind="bar")
    plt.title("Class Distribution — Genetic Disorder (train)")
    plt.xlabel("Disorder")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# Class distribution — Disorder Subclass
if "Disorder Subclass" in train_df.columns:
    plt.figure(figsize=(10, 4))
    train_df["Disorder Subclass"].value_counts(dropna=False).plot(kind="bar")
    plt.title("Class Distribution — Disorder Subclass (train)")
    plt.xlabel("Subclass")
    plt.ylabel("Count")
    plt.xticks(rotation=60)
    plt.tight_layout()
    plt.show()
elif "disorder_subclass" in eda_train.columns:
    plt.figure(figsize=(10, 4))
    eda_train["disorder_subclass"].value_counts(dropna=False).plot(kind="bar")
    plt.title("Class Distribution — Disorder Subclass (train)")
    plt.xlabel("Subclass")
    plt.ylabel("Count")
    plt.xticks(rotation=60)
    plt.tight_layout()
    plt.show()

# Histogram — WBC (white blood cells)
if "wbc_count_k_per_ul" in eda_train.columns:
    plt.figure(figsize=(6, 4))
    eda_train["wbc_count_k_per_ul"].dropna().plot(kind="hist", bins=30)
    plt.title("White Blood Cell Count Distribution (train)")
    plt.xlabel("WBC (thousand per microliter)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

# Missing values heatmap (BEFORE imputations)
plt.figure(figsize=(12, 5))
sns.heatmap(eda_train.isnull(), cbar=False)
plt.title("Missing Values Heatmap — Train Set")
plt.xlabel("Features")
plt.ylabel("Samples")
plt.tight_layout()
plt.show()

# Correlation heatmap (numeric features only)
num_cols_eda = eda_train.select_dtypes(include=["number", "float", "int"]).columns
num_cols_eda = [c for c in num_cols_eda if not c.endswith("_missing")]

if len(num_cols_eda) > 1:
    corr = eda_train[num_cols_eda].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", annot=False)
    plt.title("Correlation Matrix — Numerical Features (train)")
    plt.tight_layout()
    plt.show()


# ============================================================
# Preprocessing data
# ============================================================

# Handle duplicate column names
combined_df.columns = combined_df.columns.map(lambda c: str(c).strip())
dupe_cols = combined_df.columns[combined_df.columns.duplicated()].tolist()
if dupe_cols:
    print(f"Duplicate columns removed: {dupe_cols}")
    combined_df = combined_df.loc[:, ~combined_df.columns.duplicated()]
else:
    print("No duplicate columns found.")

# Removing irrelevant columns
cols_to_drop = [
    "patient_id", "patient_first_name", "family_name", "fathers_name",
    "institute_name", "institute_location", "status", "parental_consent"]

combined_df = combined_df.drop(columns=cols_to_drop, errors="ignore")

# Report missing values
print(f"Number of NaN values: \n{combined_df.isnull().sum()}")

# Numeric imputation
numeric_cols = combined_df.select_dtypes(include=["number", "float", "int"]).columns.tolist()
for col in numeric_cols:
    # Add missing indicator
    combined_df[col + "_missing"] = combined_df[col].isna().astype(int)
    # Median impute
    median_val = combined_df[col].median()
    combined_df[col] = combined_df[col].fillna(median_val)

# Categorical / string columns: fill with "Unknown"
cat_cols = combined_df.select_dtypes(exclude=["number", "float", "int"]).columns.tolist()
combined_df[cat_cols] = combined_df[cat_cols].fillna("Unknown")

# Standardize gender values (e.g., 'F' to 'Female', 'M' to 'Male')
if "gender" in combined_df.columns:
    combined_df["gender"] = combined_df["gender"].astype(str).str.strip().str.title()
    gender_map = {'F': 'Female', 'M': 'Male', '-99': 'Unknown'}
    combined_df["gender"] = combined_df["gender"].replace(gender_map)

    print("\nUnique values in 'gender' after cleaning:")
    print(combined_df['gender'].unique())

# Split back into train and test based on original row count
train_processed = combined_df.iloc[:n_train].reset_index(drop=True)
test_processed = combined_df.iloc[n_train:].reset_index(drop=True)

# Label Encoding
le = LabelEncoder()

# Target encoding only on train data
target_cols = ['genetic_disorder', 'disorder_subclass']
for col in target_cols:
    if col in train_processed.columns:
        train_processed[col + '_label'] = le.fit_transform(train_processed[col])
        # Keep original target columns out of features
        train_processed = train_processed.drop(columns=[col])

# Binary-like categorical columns to encode consistently
binary_cols_to_encode = [
    'maternal_gene', 'paternal_gene', 'birth_asphyxia', 'autopsy_birth_defect',
    'folic_acid_periconceptional', 'maternal_illness_history',
    'radiation_exposure_history', 'substance_abuse_history',
    'assisted_conception_ivf_art', 'prev_pregnancy_anomalies_history',
    'birth_defects', 'symptom_1', 'symptom_2', 'symptom_3', 'symptom_4',
    'symptom_5'
]

cols_to_drop_after_encoding = []
encoders_binary = {}

# Fit encoders on train, apply to both train and test to keep mappings consistent
for col in binary_cols_to_encode:
    if col in train_processed.columns:
        le_bin = LabelEncoder()
        train_processed[col + '_encoded'] = le_bin.fit_transform(
            train_processed[col].astype(str).str.strip().str.title()
        )
        encoders_binary[col] = le_bin
        cols_to_drop_after_encoding.append(col)

# Apply encoders to test (with unseen label handling)
for col, le_bin in encoders_binary.items():
    if col in test_processed.columns:
        test_vals = test_processed[col].astype(str).str.strip().str.title()
        known_classes = set(le_bin.classes_)

        # Map unseen labels
        if 'Unknown' in known_classes:
            test_vals[~test_vals.isin(known_classes)] = 'Unknown'
        else:
            fallback = le_bin.classes_[0]
            test_vals[~test_vals.isin(known_classes)] = fallback

        test_processed[col + '_encoded'] = le_bin.transform(test_vals)
        cols_to_drop_after_encoding.append(col)


train_processed = train_processed.drop(columns=cols_to_drop_after_encoding, errors='ignore')
test_processed = test_processed.drop(columns=cols_to_drop_after_encoding, errors='ignore')

print("Label Encoding for target and binary features completed.")

# One-Hot Encoding for nominal variables
for col in target_cols:
    if col in test_processed.columns:
        test_processed = test_processed.drop(columns=[col])

nominal_cols_train = train_processed.select_dtypes(include='object').columns.tolist()
nominal_cols_test = test_processed.select_dtypes(include='object').columns.tolist()

train_processed = pd.get_dummies(
    train_processed,
    columns=nominal_cols_train,
    prefix=nominal_cols_train,
    dummy_na=False
)

test_processed = pd.get_dummies(
    test_processed,
    columns=nominal_cols_test,
    prefix=nominal_cols_test,
    dummy_na=False
)

# Align columns between train and test
train_processed, test_processed = train_processed.align(
    test_processed,
    join='outer',
    axis=1,
    fill_value=0
)

print(f"Total number of columns after One-Hot Encoding: {train_processed.shape[1]}")

# ============================================================
# Train / Test split for modeling
# ============================================================

Y_train = train_processed[[TARGET_PRIMARY, TARGET_SECONDARY]]
X_train = train_processed.drop(columns=[TARGET_PRIMARY, TARGET_SECONDARY], errors='ignore')
X_test = test_processed.drop(columns=[TARGET_PRIMARY, TARGET_SECONDARY], errors='ignore')

print(f"Number of features (X_train): {X_train.shape}")
print(f"Number of features (X_test): {X_test.shape}")
print(f"Targets (Y_train): {Y_train.shape}")

# ============================================================
# Feature engineering
# ============================================================

# Handling class imbalance
Y_train_primary = Y_train['genetic_disorder_label']
print(f"Original class distribution: {Counter(Y_train_primary)}")

# Abnormality flag calculation
X_train = create_abnormal_flag(X_train.copy())
X_test = create_abnormal_flag(X_test.copy())
print(f"Number of features X_train after FE: {X_train.shape}")

# ============================================================
# Model training with Pipeline
# ============================================================

# Create validation split for demo output
X_train_small, X_val, y_train_small, y_val = train_test_split(
    X_train,
    Y_train_primary,
    test_size=0.10,
    random_state=SEED,
    stratify=Y_train_primary
)

le_y = LabelEncoder()
le_y.fit(Y_train_primary)

models = [
    ('Logistic Regression', LogisticRegression(
        max_iter=2000,
        C=0.7,
        class_weight="balanced",
        solver="lbfgs",
        random_state=SEED
    )),
    ('Random Forest', RandomForestClassifier(
        n_estimators=400,
        max_depth=18,
        min_samples_split=20,
        min_samples_leaf=8,
        max_features="sqrt",
        bootstrap=True,
        random_state=SEED,
        n_jobs=-1
    )),
    ('Support Vector Machine', SVC(C=1.0,
                                   gamma="scale",
                                   kernel="rbf",
                                   class_weight="balanced",
                                   random_state=SEED)),
    ('XGBoost', XGBClassifier(
        n_estimators=350,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=5,
        subsample=0.85,
        colsample_bytree=0.75,
        gamma=0.3,
        reg_alpha=1.0,
        reg_lambda=2.0,
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=-1
    ))
]

best_model = None
best_model_name = None
best_cv_mean = -np.inf
best_y_val_pred = None

for name, base_model in models:
    print(f"\n=== {name} ===")

    if name in ["Random Forest", "XGBoost"]:
        # Tree models
        clf = ImbPipeline(steps=[
            ('smote', SMOTE(random_state=SEED)),
            ('model', base_model)
        ])
    else:
        # Linear / SVM: scaler + PCA
        clf = ImbPipeline(steps=[
            ('scaler', StandardScaler()),
            ('smote', SMOTE(random_state=SEED)),
            ('pca', PCA(n_components=0.95, random_state=SEED)),
            ('model', base_model)
        ])

    cv_scores = cross_val_score(
        clf,
        X_train,
        Y_train_primary,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )
    cv_mean = np.mean(cv_scores)
    print(f"Mean CV Accuracy: {np.mean(cv_scores):.4f} (±{np.std(cv_scores):.4f})")

    clf.fit(X_train, Y_train_primary)
    clf.fit(X_train_small, y_train_small)

    Y_train_pred = clf.predict(X_train)
    print(classification_report(Y_train_primary, Y_train_pred))

    Y_test_pred = clf.predict(X_test)
    assert len(Y_test_pred) == len(test_df)

    # Prediction on validation set
    y_val_pred_model = clf.predict(X_val)

    if cv_mean > best_cv_mean:
        best_cv_mean = cv_mean
        best_model = clf
        best_model_name = name
        best_y_val_pred = y_val_pred_model

if best_model is not None:
    best_model_path = REPORTS_DIR / "best_model.pkl"
    joblib.dump(best_model, best_model_path)
    print(f"\nSaved best model ({best_model_name}) to: {best_model_path}")

    # Classification report (primary) on validation set
    report_primary = classification_report(
        y_val,
        best_y_val_pred,
        # target_names=le_y.classes_
    )
    report_primary_path = REPORTS_DIR / "classification_report_primary.txt"
    with open(report_primary_path, "w") as f:
        f.write(report_primary)
    print(f"Saved primary classification report to: {report_primary_path}")

    # Confusion matrix (primary) on validation set
    cm = confusion_matrix(y_val, best_y_val_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=le_y.classes_,
        yticklabels=le_y.classes_
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix — Genetic Disorder (validation)")
    plt.tight_layout()
    cm_path = REPORTS_DIR / "confusion_matrix_primary.png"
    plt.savefig(cm_path)
    plt.close()
    print(f"Saved primary confusion matrix to: {cm_path}")

    # Prediction for unlabeled test set (X_test)
    test_pred_enc = best_model.predict(X_test)
    test_pred_labels = le_y.inverse_transform(test_pred_enc)

    unlabeled_out = pd.DataFrame({
        "row_id": np.arange(len(test_df)),
        "pred_genetic_disorder": test_pred_labels,
        "pred_genetic_disorder_label": test_pred_enc,
    })
    unlabeled_path = REPORTS_DIR / "predicted_unlabeled_patients.csv"
    unlabeled_out.to_csv(unlabeled_path, index=False)
    print(f"Saved test-set predictions to: {unlabeled_path}")
else:
    print("No best model was selected; skipping artifact saving.")

# ============================================================
# Patient-level Prediction Demo (Validation Set)
# ============================================================
if best_model is not None:
    clf = best_model
    name = best_model_name

print("\n==============================")
print(f"Prediction Demo for model: {name}")
print("==============================")

# Randomly sample up to 10 validation patients
demo_idx = np.random.RandomState(SEED).choice(
    len(X_val), size=min(10, len(X_val)), replace=False
)

X_demo = X_val.iloc[demo_idx]
y_true_demo = y_val.iloc[demo_idx]

# Predictions (numeric)
y_pred_demo_enc = clf.predict(X_demo)


y_pred_demo_labels = le_y.inverse_transform(y_pred_demo_enc)
y_true_demo_labels = le_y.inverse_transform(y_true_demo)

# Probabilities
if hasattr(clf, "predict_proba"):
    proba_demo = clf.predict_proba(X_demo)
else:
    proba_demo = None

rows = []
classes = le_y.classes_

for i in range(len(X_demo)):
    row = {
        "true_label": y_true_demo_labels[i],
        "pred_label": y_pred_demo_labels[i],
        "match": "Correct" if y_pred_demo_labels[i] == y_true_demo_labels[i] else "Wrong",
    }

    if proba_demo is not None:
        top3_idx = np.argsort(proba_demo[i])[::-1][:3]
        for rank, idx in enumerate(top3_idx, start=1):
            row[f"top{rank}_class"] = classes[idx]
            row[f"top{rank}_prob"] = round(float(proba_demo[i][idx]), 3)

    rows.append(row)

demo_df = pd.DataFrame(rows)

print("\nDemo predictions:")
print(
    demo_df[
        [
            "match",
            "true_label",
            "pred_label",
            "top1_class",
            "top1_prob",
            "top2_class",
            "top2_prob",
            "top3_class",
            "top3_prob",
        ]
    ].to_string(index=False)
)

# Save demo predictions
demo_path = REPORTS_DIR / "predictions_demo.csv"
demo_df.to_csv(demo_path, index=False)
print(f"\nSaved demo predictions to: {demo_path}")

