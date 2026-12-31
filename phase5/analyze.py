"""All fixed controls. Numerical validity is separate from the sign of K-1."""
import csv, json, sys
from pathlib import Path
import numpy as np
from forecast import keys, train, reserved, data, fit, predict, ratio, csv_file, forecast
from extract import extract, omega

def guards(groups,balances):
    rows=sum(groups.values(),[])
    circ=groups["circular"]
    ref={float(r["w"]):float(r["G400"]) for r in csv.DictReader(open("../phase1-2/results/radial.csv"))
         if int(r["m"])==1}
    last={int(r["R"]):np.array([float(r[k]) for k in ("1_to_-1","-1_to_1","K")])
          for r in csv.DictReader(open("../phase4/results/measurements.csv"))
          if (r["n"],r["span"],r["epsilon"],r["m_max"],r["T"])==("32","34","0.1","3","320")}
    overlap=[abs(last[r["R"]]/np.array([r[k] for k in keys])-1).max()
             for r in groups["primary"] if r["R"]<=32 and r["T"]==768 and r["w"]==.7]
    assert len(overlap)==3
    energy={str(n):max(r["max_abs"] for r in balances if r["n"]==n) for n in (16,32)}
    threshold=dict(condition=1e5,closure=1e-9,spectral=5e-4,leakage=1e-4,cross=1e-16,
                   radial=1e-4,phase4=.01,energy=.001)
    per=[]
    for w in omega:
        part=[r for r in rows if r["w"]==w]
        fine=[r for r in part if r["n"]==32]
        errors=dict(condition=max(r["cond"] for r in part),closure=max(r["closure"] for r in part),
                    spectral=max(r["spectral"] for r in fine),leakage=max(r["leakage"] for r in fine),
                    cross=max(r["cross"] for r in circ if r["w"]==w),
                    radial=max(abs(r["G1"]-ref[w]) for r in circ if r["w"]==w),
                    energy=energy["32"])
        if w==.7: errors["phase4"]=max(overlap)
        valid=all(v<threshold[k] if k in ("condition","cross") else v<=threshold[k] for k,v in errors.items())
        per.append(dict(w=w,valid=valid,**errors))
    maxima={k:max(v[k] for v in per if k in v) for k in threshold}
    coarse={k:max(r[k] for r in groups["coarse"]) for k in ("spectral","leakage")}
    return per,dict(maxima=maxima,bounds=threshold,energy_by_grid=energy,coarse=coarse)

def extrapolate(groups,coeff,quality):
    Y=data(groups["primary"])
    limit=ratio(coeff[:,0])
    variants={"primary":limit,"direct_K":coeff[:,0]}
    for name,lo,p in [("power2",32,(2,)),("cut36",36,(2,3)),("power24",24,(2,4)),("power12",32,(1,2))]:
        variants[name]=ratio(fit(Y,lo,p)[:,0])
    for name,g,T in [("grid","coarse",768),("time","primary",688),("m5","extended",768),("edge","outer",768)]:
        variants[name]=ratio(fit(data(groups[g],T))[:,0])
    all_values=np.stack(list(variants.values()))
    shifted=abs(all_values-limit).max(axis=0)
    inside=abs(Y-predict(coeff,train)).max(axis=1)
    seen=data(groups["outer"])[:,len(train):]
    pred=predict(coeff,reserved)
    held=abs(seen-pred)
    relative=(held/abs(seen)).max(axis=1)
    u=np.maximum.reduce([shifted,inside,held.max(axis=1),np.broadcast_to([1e-16,1e-16,1e-8],limit.shape)])
    assert all(np.isfinite(z).all() for z in (all_values,inside,relative,u,pred))
    rows,models,holdout=[],[],[]
    for i,w in enumerate(omega):
        for name,values in variants.items():
            models.append(dict(w=w,model=name,**dict(zip(keys,values[i]))))
        for j,R in enumerate(reserved):
            r=dict(w=w,R=R)
            for k,key in enumerate(keys):
                r["pred_"+key]=pred[i,j,k]
                r["obs_"+key]=seen[i,j,k]
                r["rel_"+key]=held[i,j,k]/abs(seen[i,j,k])
            holdout.append(r)
        valid=bool(quality[i]["valid"] and (all_values[:,i]>0).all() and
                   (u[i]<=.01*abs(limit[i])).all() and (relative[i]<=.01).all())
        K=limit[i,2]
        sign=0 if not valid or abs(K-1)<=3*u[i,2] else (1 if K>1 else -1)
        entry=dict(w=w,**dict(zip(keys,limit[i])),valid=valid,sign=sign)
        for k,key in enumerate(keys):
            entry["u_"+key]=u[i,k]
            entry["fit_res_"+key]=inside[i,k]
            entry["max_pred_rel_"+key]=relative[i,k]
        rows.append(entry)
    return rows,models,holdout

def compare(x,y):
    diff=y["K"]-x["K"]
    threshold=3*(x["u_K"]+y["u_K"])
    return dict(w1=x["w"],w2=y["w"],delta_K=diff,threshold=threshold,
                resolved=bool(x["valid"] and y["valid"] and abs(diff)>threshold))

def main(check):
    balances={}
    groups={"primary":list(extract(32,68,8,False,balances))}
    coeff=fit(data(groups["primary"]))
    forecast(coeff,check=True)
    for g,args in [("coarse",(16,68,8,False)),("extended",(32,68,8,True)),
                   ("circular",(32,68,0,False)),("outer",(32,84,8,False))]:
        groups[g]=list(extract(*args,balances))
    measurements=sum(groups.values(),[])
    balances=list(balances.values())
    assert len(balances)==16 and len(measurements)==33*2*(4*11+15)
    quality,summary=guards(groups,balances)
    rows,models,holdout=extrapolate(groups,coeff,quality)
    pairs=[compare(x,y) for x,y in zip(rows,rows[1:])]
    lo,hi=[op(rows,key=lambda r:r["K"]) for op in (min,max)]
    summary.update(runs=len(balances),frequencies=len(rows),valid=sum(r["valid"] for r in rows),
                   persistent=sum(r["sign"]==1 for r in rows),reversed=sum(r["sign"]==-1 for r in rows),
                   unresolved=[r["w"] for r in rows if not r["sign"]],extrema=compare(lo,hi),
                   K_min=lo["K"],K_max=hi["K"],K_at_070=rows[8]["K"],
                   max_uncertainty={k:max(r["u_"+k]/abs(r[k]) for r in rows) for k in keys},
                   max_holdout_rel={k:max(r["rel_"+k] for r in holdout) for k in keys},
                   decreasing=sum(bool(r["delta_K"]<0) for r in pairs),
                   resolved_steps=sum(r["resolved"] for r in pairs))
    for name,table in [("measurements",measurements),("energy",balances),("guards",quality),
                       ("limits",rows),("models",models),("holdout",holdout),("neighbors",pairs)]:
        csv_file(name,table,check)
    report=json.dumps(summary,indent=2,allow_nan=False,default=lambda x:x.item())+"\n"
    path=Path("results/summary.json")
    if check:
        if path.read_text()!=report: raise ValueError("Summary mismatch")
    else: path.write_text(report)
    print(report,end="")
    if not all(r["valid"] for r in quality): sys.exit("Check numerical controls")
    if summary["valid"]!=len(rows): sys.exit("Some extrapolations failed validation")

if __name__=="__main__": main("--check" in sys.argv)
