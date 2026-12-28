import {test} from 'node:test';import assert from 'node:assert/strict';import fs from 'node:fs';
import {validate,score,shapEstimate,limeEstimate} from '../lib/model.mjs';
const model=JSON.parse(fs.readFileSync(new URL('../public/model.json',import.meta.url)));
const parity=JSON.parse(fs.readFileSync(new URL('./parity.json',import.meta.url)));
test("Browser inference matches Python on 40 synthetic inputs",()=>{for(const {input,score:expected} of parity){validate(model,input);assert.ok(Math.abs(score(model,input)-expected)<1e-10);}});
test("Rejects out of domain and missing data",()=>{const x=parity[0].input.slice();x[0]=999;assert.throws(()=>validate(model,x));assert.throws(()=>validate(model,[]));});
test("SHAP estimates sum to output minus baseline",()=>{const x=parity[0].input;const s=shapEstimate(model,x,64);assert.ok(Math.abs(s.base+s.values.reduce((a,b)=>a+b,0)-score(model,x))<1e-10);});
test("LIME produces finite local coefficients",()=>{const l=limeEstimate(model,parity[1].input,300);assert.equal(l.values.length,15);assert.ok(l.values.every(Number.isFinite));assert.ok(Number.isFinite(l.localFit));});
