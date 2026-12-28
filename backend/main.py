"""Optional PRIVATE local FastAPI research engine for the full ensemble.

Not required for Vercel or public UI. Train first; do not publish private joblib.
Run with uvicorn backend.main:app --host 127.0.0.1 --port 8000
"""
from functools import lru_cache
from pathlib import Path
import math
import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt

ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title="GlucoCare AI – local research engine",description="Local-only research prototype. Not a medical device. Do not submit real patient identifiers.")
class Request(BaseModel):
 model_config=ConfigDict(extra="forbid")
 features:dict[str,StrictFloat|StrictInt]
 model:str="direct"
@lru_cache
def bundle():
 p=ROOT/"private"/"models.joblib"
 if not p.exists(): raise HTTPException(503,"Run research/train.py on the original binary dataset first.")
 # Never load joblib from unknown sources.
 return joblib.load(p)
def vector(req):
 b=bundle(); schema=b["features"]
 if set(req.features)!={f["key"] for f in schema}:raise HTTPException(422,"Exactly the 15 schema keys are required.")
 values=[]
 for f in schema:
  v=float(req.features[f["key"]])
  if not math.isfinite(v) or not f["min"]<=v<=f["max"]: raise HTTPException(422,f["key"]+": out of observed training range")
  if "levels" in f and v not in [k for k,p in f["levels"]]:raise HTTPException(422,f["key"]+": invalid code")
  values.append(v)
 return b,pd.DataFrame([values],columns=[f["column"] for f in schema])
def predict_matrix(b,frame,name):
 if name=="direct":return b["direct"].predict_proba(frame)
 if name in b["learners"]:return b["learners"][name].predict_proba(frame)
 if name in ("meta","stacked"):
  features=np.column_stack([p.predict_proba(frame)[:,1] for p in b["learners"].values()])
  return b[name].predict_proba(features)
 raise HTTPException(422,"Unknown model")
@app.get("/health")
def health():return {"ready":(ROOT/"private"/"models.joblib").exists(),"research_only":True}
@app.get("/schema")
def schema():return bundle()["features"]
@app.post("/predict")
def predict(req:Request):
 b,frame=vector(req);p=float(predict_matrix(b,frame,req.model)[0,1])
 return {"model":req.model,"class_score":p,"class":int(p>=.5),"research_only":True,"calibrated":False}
@app.post("/explain")
def explain(req:Request):
 """Actual Python SHAP package and LIME package on direct bagging.
 The live browser uses portable approximations; this endpoint provides a private
 reference implementation using the same fitted direct model."""
 if req.model!="direct": raise HTTPException(422,"Python explanations currently support direct bagging only.")
 b,frame=vector(req);direct=b["direct"];forest=direct.named_steps["model"];z=direct[:-1].transform(frame)
 values=np.zeros(z.shape[1]);baseline=0.
 for est,fs in zip(forest.estimators_,forest.estimators_features_):
  exp=shap.TreeExplainer(est);v=np.asarray(exp.shap_values(z[:,fs]))
  values[fs]+=(v[0,:,1] if v.ndim==3 else v[0])/len(forest.estimators_)
  baseline+=float(np.asarray(exp.expected_value).ravel()[-1])/len(forest.estimators_)
 # Synthetic independent aggregate background, not raw patient rows.
 rng=np.random.default_rng(42);background=[];schema=b["features"]
 for f in schema:
  if "levels" in f:
   categories,p=zip(*f["levels"]);background.append(rng.choice(categories,1500,p=np.array(p)/sum(p)))
  else: background.append(np.interp(rng.random(1500),np.linspace(0,1,len(f["quantiles"])),f["quantiles"]))
 background=np.column_stack(background);categorical=[i for i,f in enumerate(schema) if "levels" in f]
 lime=LimeTabularExplainer(background,feature_names=[f["label"] for f in schema],class_names=["Non-GDM","GDM"],categorical_features=categorical,random_state=42,discretize_continuous=True)
 pred=lambda z:direct.predict_proba(pd.DataFrame(z,columns=frame.columns))
 local=lime.explain_instance(frame.iloc[0].to_numpy(),pred,labels=(1,),num_features=15,num_samples=1000)
 return dict(model="direct",class_score=float(pred(frame.to_numpy())[0,1]),shap={"baseline":baseline,"values":dict(zip([f["key"] for f in schema],values.tolist()))},lime={"features":local.as_list(label=1),"local_r2":float(local.score)},research_only=True)
