# GlucoCare AI

A Next.js/React web interface for the paper **A Comprehensive Machine Learning Framework for Gestational Diabetes Prediction and Risk Analysis utilizing Explainable AI** by Yashraj Sharma, Suvajit Majhi, Rekharani Mahanta, Avik Kumar Das, and Apurba Nandi.

**Research / educational prototype only. Not a clinical diagnostic, early screening, or decision-support tool.** Do not submit real patient information. Clinical units and the source mapping of the 0/1/2 prior-pregnancy code are not verified.

## 1. Run the website on Windows

Install Node.js 22 LTS or later (Next.js requires a supported Node version). Extract this ZIP, open the `GlucoCare-AI` folder in VS Code, open its terminal, and run:

```bash
npm ci
npm run dev
```

Open http://localhost:3000. Click **Start model assessment**, then **Synthetic demo**, then **Run model assessment**. The example is constructed from training aggregates, not copied from a real record. Review the score, SHAP and LIME tabs, or choose **Print / save PDF** and select Save as PDF in your browser.

To test and make a production build:

```bash
npm test
npm run build
npm start
```

`npm start` serves the already-built static website using Python's standard library; it is not needed for Vercel. Do not double-click index.html; serve it over HTTP.

## 2. Deploy on Vercel

**Before public deployment:** confirm the original dataset's license, permissions for publication of model parameters and derived results, and obtain any required review. The webpage does not contain raw patient records or transmit form inputs. Nevertheless, trained model parameters can carry residual privacy risk. Do not market the site as a diagnostic or medical treatment product.

1. Extract the ZIP and open the inner `GlucoCare-AI` folder.
2. Create a GitHub repository and add the project files. Never commit the original dataset, private model bundle, .env, node_modules or .next. The provided .gitignore excludes them. You can omit the prebuilt standalone folder if using Git.
3. On Vercel, choose Add New → Project and import the GitHub repository.
4. Framework preset: **Next.js**. Root directory: the folder that contains `package.json` and `vercel.json`. Install command: default (`npm ci` for a lock file). Build command: `npm run build`. Output directory: `out` (see vercel.json). Use Node 22 or 24 if available.
5. No API secret, database, environment variable or Python runtime is required. Deploy.
6. Open the assigned *.vercel.app URL and try the synthetic demo.

Alternatively, after the permissions check, drag the **contents of the prebuilt `standalone/` directory** into Vercel Drop (https://vercel.com/drop) or deploy that directory as Framework Preset Other, no build, with output directory `.`. It contains the same static production build and starts with index.html. All assets must stay together.

Vercel docs: https://vercel.com/docs/builds/configure-a-build and https://vercel.com/changelog/vercel-drop. This package was built and tested locally; it has not been deployed to a Vercel account.

## 3. What is live vs research-only?

| Component | Implementation |
|---|---|
| Website | Next.js App Router + React, static export; responsive dashboard and dark mode |
| Live model | 50-tree direct BaggingClassifier from notebook 2, retrained from uploaded original binary workbook; exported trees run in a browser Web Worker |
| Live inputs | All 15 original predictors, required and validated against observed training ranges; raw prior-GDM code 0/1/2 |
| Local SHAP | Reproducible Monte Carlo interventional Shapley estimates via 160 random permutations and synthetic independent references |
| Local LIME | Browser implementation of distance-weighted ridge surrogate over retain/replace masks; 900 perturbations, weighted local R² |
| Global SHAP | Python TreeExplainer, aggregated over the 50 direct bagging trees on held-out data |
| Other classifiers | All 12 original model families plus logistic meta-learning and stacked bagging trained and compared offline |
| Optional Python backend | Private local FastAPI service exposes all 12 learners, meta, stacked and direct prediction; direct model's Python SHAP/LIME |
| PDF | Browser print layout; use Print / save PDF |
| Data | No real input records stored in the repo; no backend call for public UI |

Why direct bagging is deployed: the original second notebook explicitly uses it for raw-feature prediction and explains it using SHAP. Exporting the model's learned tree arrays makes true Vercel-only inference possible without shipping scientific Python dependencies, training rows retained by KNN, or requiring another service. The 12-model stack is evaluated and reproducible but is not the default model advertised by the browser form. The local Python backend is optional and is not automatically connected to the site.

The exported model and source code use 0.5 as a model decision threshold. Scores are uncalibrated. No clinically meaningful high/medium/low risk bands are assigned.

## 4. Reproduce the research or modify the ML model

Install Python 3.12 (the tested version); open a terminal in this folder.

Copy **Gestational Diabetic Dat Set.xlsx** from your original uploaded archive into `data/`. Do not copy the separate multiclass CSV. Keep this file private.

Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r research/requirements.txt
python research/train.py --data "data/Gestational Diabetic Dat Set.xlsx"
npm test
npm run build
```

Mac/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r research/requirements.txt
python research/train.py --data "data/Gestational Diabetic Dat Set.xlsx"
npm test
npm run build
```

The notebook `research/Corrected_GDM_Research.ipynb` is another entry point. The training script fits from raw data, regenerates public/model.json and public/metrics.json, synthetic parity fixtures, and optional private/models.joblib. Use --no-private if you do not need the private pipeline. The bundled prebuilt standalone copy is not updated automatically after retraining; use the new out/ directory instead.

### Optional local FastAPI

After the training script creates private/models.joblib:

```bash
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Visit http://127.0.0.1:8000/docs. `GET /schema` returns allowed feature keys; `POST /predict` takes {"features":{... all 15 keys ...},"model":"direct"}. Model can be "direct", "meta", "stacked", or an exact base learner name from the benchmark table. `POST /explain` (direct model only) computes Python TreeSHAP and LimeTabularExplainer output. This is a local research service; it has no authentication, and must not be publicly exposed without hardening, privacy review, and separate hosting.

## 5. What changed compared with the original notebooks?

- Use the raw binary Excel file instead of the already-imputed CSV. Exclude Case Number and keep labels 0/1 out of predictors.
- The three prior-pregnancy raw codes are preserved. The paper describes this field as binary, but the workbook actually contains 0, 1, and 2. No unsupported clinical mapping is invented.
- Split first with grouped stratified folds, so exact duplicate feature rows stay together. Fit scaler and distance-weighted KNN imputer (k=3) only on training fold data. Scaling before imputation makes distance computations less dependent on units.
- Use one outer holdout for every model, with 5 inner folds to generate out-of-fold base predictions for meta learning. The logistic meta-learner is an explicit design choice; meta bagging uses the notebook's 50-tree settings. The previous code created meta training data from held-out base predictions and then split it again.
- Keep the separate direct bagging branch for actual raw-feature inference and SHAP. The previous notebook had incomplete LIME, undefined variables and a random-data risk demo. These are replaced with real model calls, actual Python XAI and portable local estimates.
- Do not trim IQR outliers or impute labels; the notebook did not define reproducible outlier treatment. Observed values are retained; UI bounds are training-data support, not clinical reference intervals.
- No data leakage from imputation/scaling across folds. Residual leakage through diagnostic/label proxies or data provenance cannot be ruled out.

## 6. Results and caveats

See research/RESULTS.md and the website's model performance page for measured results and assumptions. The headline published accuracy is retained only as a clearly labeled historical reference. Complete-case evaluation is much poorer than the all-case estimate. The dataset uses OGTT, which may already encode diagnostic information; no claim of clinical early prediction is warranted. Additional prospective and independent validation is necessary.

## 7. Directory structure

- app/ and components/ – interface
- lib/ – tested portable model runtime and explanation worker
- public/ – exported model and computed aggregate research metrics
- research/ – reproducible Python training, requirements, corrected notebook and results
- backend/ – optional local FastAPI research engine
- tests/ – synthetic Python-to-JS parity fixtures and runtime tests
- data/ and private/ – instructions only, private files intentionally excluded
- standalone/ – prebuilt Vercel-ready static site (optional alternative)
- package.json, package-lock.json, next.config.mjs, vercel.json – build/deploy configuration
