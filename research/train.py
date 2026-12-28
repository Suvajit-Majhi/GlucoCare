"""Train on original binary workbook, with grouped held-out evaluation and honest stacking.

Usage: python research/train.py --data data/"Gestational Diabetic Dat Set.xlsx"
Run from project root. Private sklearn artifacts include imputation/KNN training rows.
"""
import argparse, json, os, pathlib, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import sklearn, joblib
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, brier_score_loss)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier,
    GradientBoostingClassifier, BaggingClassifier)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import shap

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEED=42
TARGET="Class Label(GDM /Non GDM)"
FEATURES=[
 ("age","Age","Age","years","integer"),("pregnancies","No of Pregnancy","Number of pregnancies",None,"integer"),
 ("previous","Gestation in previous Pregnancy","Previous pregnancy GDM code",None,"code"),
 ("bmi","BMI","Body mass index","kg/m²","number"),("hdl","HDL","HDL cholesterol","dataset units","number"),
 ("family","Family History","Family history of diabetes",None,"binary"),
 ("loss","unexplained prenetal loss","Unexplained prenatal loss",None,"binary"),
 ("large","Large Child or Birth Default","Large child / birth defect history",None,"binary"),
 ("pcos","PCOS","PCOS",None,"binary"),("sys","Sys BP","Systolic blood pressure","dataset units","number"),
 ("dia","Dia BP","Diastolic blood pressure","dataset units","number"),("ogtt","OGTT","OGTT","dataset units","number"),
 ("hb","Hemoglobin","Hemoglobin","dataset units","number"),
 ("sedentary","Sedentary Lifestyle","Sedentary lifestyle",None,"binary"),
 ("prediabetes","Prediabetes","Prediabetes",None,"binary")]
COLS=[f[1] for f in FEATURES]

def prep(model): return Pipeline([("scale",StandardScaler()),("impute",KNNImputer(n_neighbors=3,weights="distance")),("model",model)])
def bag(): return BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED),n_estimators=50,max_samples=.8,max_features=1.,bootstrap=True,random_state=SEED,n_jobs=2)
def learners():
 return {
  "SVM": SVC(C=1,kernel="rbf",gamma="scale",probability=True,random_state=SEED),
  "Random Forest": RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=2),
  "Decision Tree": DecisionTreeClassifier(random_state=SEED),
  "XGBoost": XGBClassifier(n_estimators=100,random_state=SEED,n_jobs=2,tree_method="hist"),
  "AdaBoost": AdaBoostClassifier(n_estimators=50,random_state=SEED),
  "Extra Trees": ExtraTreesClassifier(n_estimators=100,random_state=SEED,n_jobs=2),
  "LightGBM": LGBMClassifier(n_estimators=100,random_state=SEED,n_jobs=2,verbosity=-1),
  "CatBoost": CatBoostClassifier(iterations=100,depth=6,learning_rate=.1,verbose=False,random_state=SEED,thread_count=2,allow_writing_files=False),
  "Gradient Boosting": GradientBoostingClassifier(n_estimators=100,learning_rate=.1,max_depth=3,random_state=SEED),
  "Naive Bayes": GaussianNB(),
  "KNN": KNeighborsClassifier(n_neighbors=5),
  "Logistic Regression": LogisticRegression(max_iter=1000,random_state=SEED)
 }

def scores(y,p, name):
 p=np.asarray(p); pred=(p>=.5).astype(int)
 fpr,tpr,_=roc_curve(y,p)
 return dict(name=name,accuracy=float(accuracy_score(y,pred)),precision=float(precision_score(y,pred,zero_division=0)),
  recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)),
  auc=float(roc_auc_score(y,p)),brier=float(brier_score_loss(y,p)),
  confusion=confusion_matrix(y,pred,labels=[0,1]).tolist(),
  roc=[[round(float(a),6),round(float(b),6)] for a,b in zip(fpr,tpr)],n=len(y))

def proba(pipe,X): return pipe.predict_proba(X)[:,1]
def export_tree(est, feature_subset):
 t=est.tree_; v=t.value[:,0,:]
 p=np.divide(v[:,1],v.sum(axis=1),out=np.zeros(len(v)),where=v.sum(axis=1)!=0)
 feature=[int(feature_subset[f]) if f>=0 else -1 for f in t.feature]
 return dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=feature,threshold=t.threshold.tolist(),p=p.tolist())

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--data",required=True);ap.add_argument("--no-private",action="store_true",help="Do not persist fitted pipelines containing clinical rows.")
 args=ap.parse_args()
 raw=pd.read_excel(args.data) if args.data.lower().endswith(".xlsx") else pd.read_csv(args.data)
 if TARGET not in raw: raise ValueError("Use the original binary workbook, not the separate multiclass CSV")
 X=raw[COLS].apply(pd.to_numeric,errors="raise");y=raw[TARGET].to_numpy()
 if set(np.unique(y))!={0,1}: raise ValueError("Binary labels 0/1 required.")
 # Hash exact feature rows (including NaNs) to avoid exact duplicate cross-split leakage.
 groups=pd.util.hash_pandas_object(X,index=False).to_numpy()
 outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
 tr,te=next(outer.split(X,y,groups)); assert not set(groups[tr])&set(groups[te])
 Xt,Xv=X.iloc[tr],X.iloc[te];yt,yv=y[tr],y[te]
 folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED+1).split(Xt,yt,groups[tr]))
 oof=np.zeros((len(tr),12));test=np.zeros((len(te),12));metrics=[];fitted={}
 for i,(name,model) in enumerate(learners().items()):
  print("Fitting",name,flush=True)
  for a,b in folds:
   pipe=prep(clone(model));pipe.fit(Xt.iloc[a],yt[a]);oof[b,i]=proba(pipe,Xt.iloc[b])
  pipe=prep(clone(model));pipe.fit(Xt,yt);test[:,i]=proba(pipe,Xv);fitted[name]=pipe
  metrics.append(scores(yv,test[:,i],name))
 meta=LogisticRegression(max_iter=1000,random_state=SEED).fit(oof,yt)
 meta_bag=bag().fit(oof,yt)
 metrics.extend([scores(yv,meta.predict_proba(test)[:,1],"Meta-learning (logistic)"),
                 scores(yv,meta_bag.predict_proba(test)[:,1],"Stacked bagging")])
 print("Fitting direct bagging",flush=True)
 direct=prep(bag()).fit(Xt,yt);p=proba(direct,Xv);direct_metrics=scores(yv,p,"Direct bagging (live)")
 metrics.append(direct_metrics)
 complete=~Xv.isna().any(axis=1).to_numpy()
 complete_metrics=scores(yv[complete],p[complete],"Direct bagging – complete cases")
 cols_no=[c for c in COLS if c!="OGTT"]
 without=prep(bag()).fit(Xt[cols_no],yt)
 no_ogtt=scores(yv,proba(without,Xv[cols_no]),"Direct bagging without OGTT")
 # Aggregate training statistics only; no input rows exported. Reference distribution
 # is synthetic independent draws from these quantiles / category frequencies.
 schema=[]
 for key,col,label,unit,kind in FEATURES:
  vals=Xt[col].dropna()
  entry=dict(key=key,column=col,label=label,unit=unit,kind=kind,min=float(vals.min()),max=float(vals.max()),
             missing=int(X[col].isna().sum()),median=float(vals.median()))
  if kind in ("binary","code","integer"):
   counts=vals.value_counts(normalize=True).sort_index()
   entry["levels"]=[[int(k),float(v)] for k,v in counts.items()]
  else: entry["quantiles"]=vals.quantile(np.linspace(0,1,21)).tolist()
  schema.append(entry)
 forest=direct.named_steps["model"]; scaler=direct.named_steps["scale"]
 export=dict(version="1.0",name="Direct bagging",features=schema,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
  trees=[export_tree(e,fs) for e,fs in zip(forest.estimators_,forest.estimators_features_)])
 # Exact tree-path-dependent SHAP, averaged over the 50 trees, on the held-out cases.
 z=direct[:-1].transform(Xv);all_shap=np.zeros_like(z,dtype=float)
 for est,fs in zip(forest.estimators_,forest.estimators_features_):
  values=np.asarray(shap.TreeExplainer(est).shap_values(z[:,fs]))
  if values.ndim==3: values=values[:,:,1]
  elif values.shape!=z[:,fs].shape: raise RuntimeError("Unexpected SHAP dimensions")
  all_shap[:,fs]+=values/len(forest.estimators_)
 imp=np.mean(np.abs(all_shap),axis=0)
 global_shap=sorted([dict(key=f[0],label=f[2],value=float(v),share=float(v/imp.sum())) for f,v in zip(FEATURES,imp)],key=lambda a:-a["value"])
 reports=dict(version="1.0",records=len(X),train=len(tr),test=len(te),classCounts={str(k):int(v) for k,v in zip(*np.unique(y,return_counts=True))},
  trainCounts={str(k):int(v) for k,v in zip(*np.unique(yt,return_counts=True))},
  testCounts={str(k):int(v) for k,v in zip(*np.unique(yv,return_counts=True))},
  missingRows=int(X.isna().any(axis=1).sum()),duplicateFeatureRows=int(X.duplicated().sum()),metrics=metrics,
  deployed=direct_metrics,complete=complete_metrics,noOgtt=no_ogtt,globalShap=global_shap,
  reported={"baggingAccuracy":.9773,"auc":.998,"metaAccuracy":.9574},
  versions={"sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__},
  source="Gestational Diabetic Dat Set.xlsx (user-provided binary dataset)",split="Stratified group 5-fold, first fold held out; exact duplicate feature rows grouped; seed 42.")
 for fn,obj in [("model.json",export),("metrics.json",reports)]:
  (ROOT/"public"/fn).write_text(json.dumps(obj,separators=(",",":"),allow_nan=False))
 # Synthetic parity cases (never copy actual held-out patient rows to a public file).
 rng=np.random.default_rng(15);cases=[]
 for _ in range(40):
  vals=[int(rng.choice([k for k,p in a["levels"]])) if "levels" in a else float(rng.uniform(a["min"],a["max"])) for a in schema]
  cases.append(vals)
 expected=proba(direct,pd.DataFrame(cases,columns=COLS))
 (ROOT/"tests"/"parity.json").write_text(json.dumps([{"input":a,"score":float(b)} for a,b in zip(cases,expected)]))
 if not args.no_private:
  (ROOT/"private").mkdir(exist_ok=True)
  joblib.dump(dict(features=schema,direct=direct,learners=fitted,meta=meta,stacked=meta_bag,metrics=reports),ROOT/"private"/"models.joblib",compress=3)
 print(json.dumps({m["name"]:round(m["accuracy"],4) for m in metrics},indent=2),flush=True)
 print("Complete case",complete_metrics["accuracy"],"n",complete_metrics["n"],"without OGTT",no_ogtt["accuracy"],flush=True)

if __name__=="__main__":main()
