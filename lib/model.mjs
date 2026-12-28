// Portable inference for exported scikit-learn BaggingClassifier. Input is complete
// raw feature vector in schema order. Float32 matches sklearn tree input casting.
export function validate(model,input){
 if(!Array.isArray(input)||input.length!==model.features.length)throw new Error("Enter all 15 features.");
 model.features.forEach((f,i)=>{
  const v=input[i];
  if(typeof v!=="number"||!Number.isFinite(v))throw new Error(f.label+": enter a number.");
  if(v<f.min||v>f.max)throw new Error(f.label+": outside observed training range ("+f.min+"–"+f.max+").");
  if(f.levels&&!f.levels.some(([k])=>k===v))throw new Error(f.label+": choose a valid dataset code.");
 });
 return input;
}
export function score(model,raw){
 const x=raw.map((v,i)=>Math.fround((v-model.mean[i])/model.scale[i]));
 let sum=0;
 for(const tree of model.trees){
  let j=0;
  while(tree.left[j]!==-1)j=x[tree.feature[j]]<=tree.threshold[j]?tree.left[j]:tree.right[j];
  sum+=tree.p[j];
 }
 return sum/model.trees.length;
}
function random(seed){let a=seed>>>0;return ()=>{a+=0x6D2B79F5;let t=a;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;};}
function draw(f,rng){
 let p=rng();
 if(f.levels){for(const [k,w] of f.levels){p-=w;if(p<=0)return k;}return f.levels.at(-1)[0];}
 const i=p*(f.quantiles.length-1), a=Math.floor(i);return f.quantiles[a]+(f.quantiles[Math.min(a+1,f.quantiles.length-1)]-f.quantiles[a])*(i-a);
}
function shuffle(n,rng){let a=Array.from({length:n},(_,i)=>i);for(let i=n-1;i>0;i--){const j=Math.floor(rng()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
// Monte Carlo interventional Shapley values: synthetic independent backgrounds.
export function shapEstimate(model,x,draws=160){
 const rng=random(371),n=x.length,v=Array(n).fill(0); let baseline=0;
 for(let s=0;s<draws;s++){
  const z=model.features.map(f=>draw(f,rng));let p=score(model,z);baseline+=p;
  const order=shuffle(n,rng);
  for(const i of order){z[i]=x[i];const next=score(model,z);v[i]+=next-p;p=next;}
 }
 return {base:baseline/draws,values:v.map(a=>a/draws),samples:draws};
}
// Locally weighted ridge surrogate over interpretable binary retain/replace masks.
// LIME method: generate local perturbations, evaluate same black box, weight by
// proximity, fit interpretable linear model. Uses aggregate-distribution replacements
// rather than publishing real patient rows or the original Python package.
function solve(a,b){
 const n=b.length, m=a.map((r,i)=>[...r,b[i]]);
 for(let i=0;i<n;i++){
  let pivot=i;for(let j=i+1;j<n;j++)if(Math.abs(m[j][i])>Math.abs(m[pivot][i]))pivot=j;
  [m[i],m[pivot]]=[m[pivot],m[i]];const d=m[i][i];
  if(Math.abs(d)<1e-12)throw Error("Explanation could not be fitted.");
  for(let k=i;k<=n;k++)m[i][k]/=d;
  for(let j=0;j<n;j++)if(j!==i){const d=m[j][i];for(let k=i;k<=n;k++)m[j][k]-=d*m[i][k];}
 }
 return m.map(r=>r[n]);
}
export function limeEstimate(model,x,samples=900){
 const rng=random(842),n=x.length+1, A=Array.from({length:n},()=>Array(n).fill(0)),b=Array(n).fill(0),rows=[];
 for(let k=0;k<samples;k++){
  let mask=x.map(()=> k===0||rng()<.75?1:0), z=x.map((v,i)=>mask[i]?v:draw(model.features[i],rng));
  let p=score(model,z),changed=mask.filter(v=>!v).length,w=Math.exp(-changed/(x.length*.25)),r=[1,...mask];
  rows.push({r,p,w});for(let i=0;i<n;i++){b[i]+=w*r[i]*p;for(let j=0;j<n;j++)A[i][j]+=w*r[i]*r[j];}
 }
 for(let i=1;i<n;i++)A[i][i]+=.1;const c=solve(A,b);
 const total=rows.reduce((s,r)=>s+r.w,0),mean=rows.reduce((s,r)=>s+r.w*r.p,0)/total;
 let rss=0,tss=0;for(const {r,p,w} of rows){const fitted=r.reduce((s,a,i)=>s+a*c[i],0);rss+=w*(p-fitted)**2;tss+=w*(p-mean)**2;}
 return {values:c.slice(1),intercept:c[0],localFit:c.reduce((a,b)=>a+b,0),r2:tss>0?1-rss/tss:null,samples};
}
