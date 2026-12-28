# Verification performed

- Python training completed for 12 base models, logistic meta-learning, stacked bagging and direct bagging; same 705-case holdout.
- All 40 synthetic parity inputs matched direct scikit-learn probabilities to within 1e-10 in JavaScript.
- Input validation rejected incomplete and out-of-range data.
- Local approximate SHAP satisfied additivity; LIME surrogate produced finite coefficients.
- Next.js production static export built successfully.
- Headless Chromium desktop (1440 × 1000) and mobile (390 × 844) smoke tests passed with no page errors. Checked navigation, all 15 synthetic input fields, live inference worker, SHAP/LIME switch, benchmark, methodology page, dark mode, and mobile horizontal fit.
- Chromium print-to-PDF smoke test generated a one-page synthetic report including model output, 15 inputs and SHAP explanation.
- Optional local FastAPI test client: verified direct, stacked, meta, SVM, CatBoost outputs, direct Python SHAP additivity, Python LIME result, and invalid input rejection.
- No public hosting tested or account modified. Raw dataset license/usage rights, code mapping, units, external clinical validation and real-world effectiveness remain unverified.

The screenshots are of the tested synthetic research dashboard, not patient records.
