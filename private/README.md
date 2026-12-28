# Private artifacts (never upload)

Training writes models.joblib here. Scikit-learn KNN and imputation components retain training rows. This file is intentionally excluded from the ZIP and from Git. Do not publish it or load untrusted pickles.
