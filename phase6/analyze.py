"""Direct and extrapolated spin reversal tests from the measured fields."""
from pathlib import Path
import csv, io, json, sys
import numpy as np
from simulate import omega, modes, spins, path, radii, windows
from extract import extract

keys=("A","B","K")

def reflected(n,C,k):
    # U and J are radial scalars. A reflected sine source also changes sign.
    with np.load(path(n,C,k)) as pos, np.load(path(n,-C,k)) as neg:
        row=dict(n=n,C=C,k=k)
        for field in ("U","J"):
            a=pos[field]
            b=neg[field][...,-np.arange(2*n)]*(1 if k>0 else -1)
            row[field]=np.max(abs(a-b))/max(np.max(abs(a)),np.max(abs(b)))
    return row

def fit(y,short=False):
    keep=radii>=32 if short else radii>=24
    x=32/radii[keep]
    X=np.column_stack([np.ones_like(x),x*x] if short else [np.ones_like(x),x*x,x**3])
    p=np.array([np.linalg.lstsq(X,z[keep,:2],rcond=None)[0][0] for z in y])
    return np.column_stack((p,p[:,1]/p[:,0]))

def evaluate(n,C,balances,raw):
    rows=list(extract(n,C,balances))
    raw.extend(rows)
    y=np.array([[r[k] for k in keys] for r in rows]).reshape(2,len(omega),len(radii),3)
    return np.concatenate([y,np.stack([fit(a) for a in y])[:,:,None,:]],axis=2)

def symmetry(grid):
    def rel(x,y): return abs(x-y)/np.maximum(abs(x),abs(y))
    out=[]
    for n in (16,32):
        p,m,z=[grid[n,s] for s in (1,-1,0)]
        errors=dict(Aplus_Bminus=rel(p[...,0],m[...,1]),Bplus_Aminus=rel(p[...,1],m[...,0]),
                    K_product=abs(p[...,2]*m[...,2]-1),K_zero=abs(z[...,2]-1),
                    A0_B0=rel(z[...,0],z[...,1]))
        for it,T in enumerate(windows):
            for iw,w in enumerate(omega):
                for i,R in enumerate([*radii,"inf"]):
                    out.append(dict(n=n,T=T,w=w,R=R,**{k:v[it,iw,i] for k,v in errors.items()}))
    return out

def signals(grid):
    rows=[]
    for C in spins:
        primary,short=grid[32,C]
        coarse=grid[16,C][0]
        for label,i in [(64,-2),("inf",-1)]:
            Y=primary[:,i]
            u=np.maximum(abs(coarse[:,i]-Y),abs(short[:,i]-Y))
            if label=="inf": u=np.maximum(u,abs(fit(primary[:,:-1],True)-Y))
            u=np.maximum(u,[1e-16,1e-16,1e-12])
            assert np.isfinite(Y).all() and np.isfinite(u).all()
            for w,y,e in zip(omega,Y,u):
                valid=bool((y>0).all() and (y[:2]>3*e[:2]).all() and (e<=.01*abs(y)).all())
                direction=C*(y[2]-1)>3*e[2] if C else abs(y[2]-1)<=1e-8
                rows.append(dict(C=C,R=label,w=w,**dict(zip(keys,y)),
                                 u_A=e[0],u_B=e[1],u_K=e[2],resolved=valid,
                                 prediction=bool(valid and direction)))
    return rows

def summarize(raw,energy,fields,errors,rows):
    def peak(rr,key): return max(r[key] for r in rr)
    ref=list(csv.DictReader(Path("../phase5/results/limits.csv").read_text().splitlines()))
    plus=[r for r in rows if r["C"]==1 and r["R"]=="inf"]
    assert len(plus)==len(ref)==len(omega)
    assert all(float(b["w"])==a["w"] for a,b in zip(plus,ref))
    ref_error=max(abs(a[k]/float(b[k])-1) for a,b in zip(plus,ref) for k in keys)
    quality={}
    for n in (16,32):
        sub=[r for r in raw if r["n"]==n]
        stats={k:peak(sub,k) for k in ("cond","closure","spectral","leakage")}
        stats["energy"]=peak([r for r in energy if r["n"]==n],"max_abs")
        quality[str(n)]=stats
    err={k:peak(errors,k) for k in list(errors[0])[4:]}
    err["U"]=peak(fields,"U")
    err["J"]=peak(fields,"J")
    q=quality["32"]
    checks=dict(angles=max(err.values())<=1e-8,phase5=ref_error<=1e-8,
                condition=max(g["cond"] for g in quality.values())<1e5,
                closure=max(g["closure"] for g in quality.values())<=1e-9,
                energy=q["energy"]<=.001,spectral=q["spectral"]<=5e-4,leakage=q["leakage"]<=1e-4)
    cases={}
    for R in (64,"inf"):
        part=[r for r in rows if r["R"]==R]
        stats={}
        for C in (1,0,-1):
            rr=[r for r in part if r["C"]==C]
            stats[str(C)]=dict(resolved=sum(r["resolved"] for r in rr),
                predicted=sum(r["prediction"] for r in rr),
                K_range=[min(r["K"] for r in rr),peak(rr,"K")],
                min_eta=min(min(r["A"],r["B"]) for r in rr),
                max_rel_u=max(r["u_"+k]/r[k] for k in keys for r in rr))
        cases[str(R)]=stats
    return dict(runs=len(energy),frequencies=len(omega),comparisons=len(errors),
                max_errors=err,phase5_relative=ref_error,quality=quality,
                checks={k:bool(v) for k,v in checks.items()},cases=cases,
                all_pass=all(checks.values()) and all(r["prediction"] for r in rows))

def csv_file(name,rows,check=False):
    buf=io.StringIO()
    fields=list(dict.fromkeys(k for r in rows for k in r))
    writer=csv.DictWriter(buf,fieldnames=fields,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    p=Path("results")/(name+".csv")
    if check:
        if p.read_text()!=buf.getvalue(): raise ValueError(f"Mismatch in {p}")
    else: p.write_text(buf.getvalue())


def main(check):
    raw,energy=[],[]
    grid={(n,C):evaluate(n,C,energy,raw) for n in (16,32) for C in spins}
    assert len(energy)==24 and len(raw)==4356
    fields=[reflected(n,C,k) for n in (16,32) for C in (1,0) for k in modes]
    errors=symmetry(grid)
    rows=signals(grid)
    assert len(errors)==1584 and len(rows)==198
    result=summarize(raw,energy,fields,errors,rows)
    for name,table in [("measurements",raw),("energy",energy),("fields",fields),
                       ("symmetry",errors),("transfers",rows)]:
        assert all(np.isfinite(v) for r in table for v in r.values() if v!="inf")
        csv_file(name,table,check)
    report=json.dumps(result,indent=2,allow_nan=False,default=lambda x:x.item())+"\n"
    summary=Path("results/summary.json")
    if check:
        if summary.read_text()!=report: raise ValueError("Summary mismatch")
    else: summary.write_text(report)
    print(report,end="")
    if not result["all_pass"]: sys.exit("Check protocol failures")

if __name__=="__main__": main("--check" in sys.argv)
