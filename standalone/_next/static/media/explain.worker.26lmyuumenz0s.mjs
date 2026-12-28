import {validate,score,shapEstimate,limeEstimate} from "./model.mjs";
self.onmessage=({data:{model,input}})=>{
 try{validate(model,input);const p=score(model,input);self.postMessage({p,shap:shapEstimate(model,input),lime:limeEstimate(model,input)});}
 catch(e){self.postMessage({error:e.message||"Explanation failed."});}
};
