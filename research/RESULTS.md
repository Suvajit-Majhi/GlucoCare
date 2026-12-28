# Corrected experimental results

Original binary workbook: 3,525 rows; 2,153 Non-GDM and 1,372 GDM. 2,999 rows contain missing predictors, and 4 exact duplicate predictor rows (beyond first occurrence).

Split: Stratified group 5-fold, first fold held out; exact duplicate feature rows grouped; seed 42. 2,820 train / 705 test. Outer test distribution: {'0': 430, '1': 275}. All models were tested on this same outer holdout. Precision, recall and F1 refer to class 1 (GDM). Classification cutoff is 0.5, not a medical criterion.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| SVM | 96.88% | 0.941 | 0.982 | 0.961 | 0.998 |
| Random Forest | 96.88% | 0.935 | 0.989 | 0.961 | 0.998 |
| Decision Tree | 95.46% | 0.935 | 0.949 | 0.942 | 0.954 |
| XGBoost | 96.45% | 0.943 | 0.967 | 0.955 | 0.998 |
| AdaBoost | 96.74% | 0.947 | 0.971 | 0.959 | 0.994 |
| Extra Trees | 96.74% | 0.941 | 0.978 | 0.959 | 0.998 |
| LightGBM | 96.88% | 0.941 | 0.982 | 0.961 | 0.998 |
| CatBoost | 97.30% | 0.948 | 0.985 | 0.966 | 0.998 |
| Gradient Boosting | 96.60% | 0.931 | 0.985 | 0.958 | 0.998 |
| Naive Bayes | 93.48% | 0.910 | 0.924 | 0.917 | 0.971 |
| KNN | 97.16% | 0.944 | 0.985 | 0.964 | 0.991 |
| Logistic Regression | 96.88% | 0.935 | 0.989 | 0.961 | 0.989 |
| Meta-learning (logistic) | 96.60% | 0.940 | 0.975 | 0.957 | 0.998 |
| Stacked bagging | 96.88% | 0.944 | 0.978 | 0.961 | 0.998 |
| Direct bagging (live) | 96.03% | 0.924 | 0.978 | 0.951 | 0.996 |

## Critical sensitivity checks

- Direct bagging: **96.03%**, AUC 0.996 on 705 test rows, including imputed predictors.
- Direct bagging, complete held-out cases: **77.14%**, AUC 0.888 on 105 rows. This is the subset most relevant to the full-input UI. It is not a separate external test. Complete cases may differ systematically from missing-data cases.
- Direct bagging refit without OGTT: **96.74%** on the same outer holdout. This sensitivity check does not establish early predictive validity.
- Stack with bagged meta-learner: 96.88%. The public demo does NOT use this model.
- Original paper reported 97.73% bagging accuracy and 0.998 AUC. That experiment is not directly comparable. We did not tune the corrected experiment to match those numbers.
- Prior pregnancy field observed as 0/1/2, with no verified codebook. Units for lab measurements not specified by workbook. Caution: source target may overlap with OGTT and other proxies. No external validation or calibration.
