
# Genetic Disorder Prediction – Multiclass Classification

This project focuses on predicting genetic disorders using patient demographics, clinical history, symptoms, and laboratory test results. The dataset comes from the Kaggle/HackerEarth challenge “Of Genomes and Genetics.” It contains two related target variables:

- genetic_disorder – the primary target, describing the type of disorder
- disorder_subclass – a more granular subclass of the disorder

Early experimentation showed that subclass prediction is extremely unstable due to severe imbalance and missingness, so the current pipeline focuses on modeling the genetic_disorder variable.

The project includes data exploration, preprocessing, feature engineering, model training, evaluation, and test-set prediction generation.

---

## Project Overview

The goal is to classify each patient into one of the categories defined by genetic_disorder, which in this dataset include: Mitochondrial genetic inheritance disorders, Single-gene inheritance diseases, Multifactorial genetic inheritance disorders, Nan / missing diagnoses (present in raw data).

The dataset also includes a detailed subclass label, disorder_subclass, containing values such as Leigh syndrome, mitochondrial myopathy, cystic fibrosis, diabetes, and others. However, due to strong imbalance and noise, subclass prediction was not used in the final model.

The workflow follows a structured pipeline similar to other clinical ML projects: data cleaning, EDA, preprocessing, model selection, validation, and exporting predictions.

---

## Dataset Overview

The dataset includes numeric features (e.g., patient_age, blood_cell_count, wbc_count_k_per_ul, various symptom/test scores), numerous categorical medical-history variables, and several administrative columns originally containing names or institution information. These administrative fields were inspected and later removed because they introduced strong leakage into the target.

During EDA, class imbalance was observed at both target levels. Numerical features showed minimal correlation, and many columns contained substantial missing values, requiring careful preprocessing. Duplicate records were also common in the training set and were removed to avoid biased evaluation.

---

## Preprocessing and Feature Engineering

Preprocessing included merging train and test files for consistent cleaning, removing exact duplicates, normalizing column names into snake_case, and dropping leakage-prone fields such as patient names, institute names, and parental consent fields.

Missing values in numerical columns were imputed using the median, and categorical variables were imputed with "Unknown" before one-hot encoding. Binary fields were standardized into interpretable categories.

Several feature-engineering ideas were tested throughout the project. Mutual information filtering, interaction features, numeric binning, hierarchical subclass modeling, and SMOTENC oversampling were explored but did not generalize well on this dataset. A few simple engineered features—such as total symptom scores or combined test metrics—were retained when they demonstrated consistent benefit. Overall, the dataset rewarded light, clean preprocessing rather than aggressive feature transformations.

---

## Modeling and Evaluation

Four models were trained under a unified preprocessing pipeline: Logistic Regression, Random Forest, Linear SVM, and XGBoost. The target was the primary label genetic_disorder, encoded into numerical classes using Label Encoder. Evaluation included cross-validation accuracy and classification reports.

XGBoost emerged as the most stable model across validation folds, offering the best balance between bias and variance for this dataset. The final script outputs the trained model, evaluation metrics, confusion matrix, prediction demo for validation patients, and predictions for the unlabeled test set.

---

## Results

The final model achieves moderate accuracy, reflecting the dataset’s limitations—strong class imbalance, large missing segments, low correlation among features, and limited biological signal. Performance is strongest on majority classes within genetic_disorder, while minority classes remain challenging. The "reports" folder contains all artifacts produced during training, including predictions and visual diagnostics.

---

## Challenges and Lessons Learned

A significant challenge was identifying and removing data leakage. Several administrative fields strongly correlated with the target and had to be excluded for the model to behave realistically. Complex feature engineering was also tested but produced little improvement; the weak underlying structure of the data meant that additional transformations tended to amplify noise rather than strengthen signal. Subclass prediction proved especially unstable due to extreme imbalance within `disorder_subclass`, and was ultimately removed from the final modeling objective. The project demonstrated the importance of focusing on data quality and preprocessing over model complexity when dealing with noisy biomedical datasets.

---

## Future Work

- Incorporate cost-sensitive learning or class-weight tuning to directly address the severe imbalance in the genetic_disorder classes.
- Explore calibrated models (Platt scaling, isotonic regression) to improve probability reliability for clinical decision-making.
- Experiment with tabular deep learning models such as FT-Transformer, TabNet, or NODE, which may extract nonlinear interactions missed by tree-based models.
- Engineer domain-informed composite features, e.g., maternal risk scores, aggregated neonatal risk indices, or symptom severity clusters.
- Apply unsupervised representation learning (autoencoders, embeddings) to compress the high-dimensional categorical space.
- Replace simple median/Unknown imputation with advanced methods like MissForest, IterativeImputer, or GAIN to capture deeper structure in incomplete data.
- Reframe disorder_subclass prediction as a hierarchical task, where parent prediction guides subclass modeling only when sufficient evidence exists.
- Consider semi-supervised clustering to discover latent subclasses instead of predicting unreliable labeled ones.

---

## Getting Started

To replicate this environment and analysis locally:

1. Clone the repository:

git clone https://github.com/mima-milovanov/genetic-disorder-prediction
cd genetic-disorder-prediction

2. Install Python dependencies:
pip install -r requirements.txt

3. Run the main pipeline:
python main.py


