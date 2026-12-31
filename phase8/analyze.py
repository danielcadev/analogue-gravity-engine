"""Energy difference on the measured spin grid and the circular Born prediction."""
import csv, io, json, sys
from pathlib import Path
import numpy as np
from simulate import allspins, controls, new, h, omega, radii, windows
from extract import extract

def read(file):
    with open(file) as f: return list(csv.DictReader(f))

def numeric(file):
    return [{k:float(x) for k,x in r.items()} for r in read(file)]

def fit(y,short=False):
    select=radii>=(32 if short else 24)
    x=32/radii[select]
    X=np.array([np.ones_like(x),x*x] if short else [np.ones_like(x),x*x,x**3]).T
    return np.array([np.linalg.lstsq(X,t[select],rcond=None)[0][0] for t in y])

def samples(cs):
    # No 2D evolution in the analysis. The old rings and the new ones are treated alike.
    old=numeric("../phase7/results/measurements.csv")
    previous=numeric("../phase7/results/energy.csv")
    rings,raw,energy={},[],[]
    for n in (16,32):
        for c in cs:
            if c in controls:
                rows=[r for r in old if (r["n"],r["C"])==(n,c)]
            else:
                rows=list(extract(n,c,energy))
                raw.extend(rows)
            assert [(r["T"],r["w"],r["R"]) for r in rows]==[(t,w,x) for t in windows for w in omega for x in radii]
            rings[n,c]=np.array([(r["A"],r["B"]) for r in rows]).reshape(2,len(omega),len(radii),2)
    variants={}
    for R in ("64","inf"):
        def observation(n,it,short=False):
            y=[rings[n,c][it] for c in cs]
            return np.array([fit(t,short) if R=="inf" else t[:,-1] for t in y])
        vv=[observation(32,0),observation(16,0),observation(32,1)]
        if R=="inf": vv.append(observation(32,0,True))
        variants[R]=np.array(vv) # variant x C x omega x {A,B}
    return variants,raw,energy,old,previous

def vertex(x,d,j,side=1):
    if j<side or j+side>=len(x): return None
    ids=slice(j-side,j+side+1)
    a,b,c=np.polyfit(x[ids]-x[j],d[ids],2)
    if a>=0: return None
    loc=x[j]-b/(2*a)
    if not x[j-side]<=loc<=x[j+side]: return None
    return np.array([loc,c-b*b/(4*a)])

def peak(x,values):
    # Only nonnegative C. Track any competing maximum and all resolved reversals.
    deltas=values[:,:,1]-values[:,:,0]
    d=deltas[0]
    u=np.maximum(1e-16,abs(deltas-d).max(axis=0))
    j=np.argmax(d)
    group=np.flatnonzero(d[j]-d<=3*(u+u[j]))
    a,b=int(group[0]),int(group[-1])
    interior=(a>0 and b<len(d)-1 and len(group)==b-a+1)
    diff=np.diff(d)
    signs=np.sign(diff[abs(diff)>3*(u[1:]+u[:-1])])
    turns=int(np.sum(np.diff(signs)!=0))
    v=vertex(x,d,j)
    v5=vertex(x,d,j,2)
    others=[vertex(x,q,np.argmax(q)) for q in deltas[1:]]+[v5]
    valid=v is not None and all(z is not None for z in others)
    spread=abs(np.array(others)-v).max(axis=0) if valid else [None,None]
    def value(k): return None if v is None else v[k]
    out=dict(C_sample=x[j],delta=d[j],u_delta=u[j],ties=len(group),interior=interior,
             left=x[a-1] if a else None,right=x[b+1] if b+1<len(x) else None,turns=turns,
             C_fit=value(0),height_fit=value(1),C_5=None if v5 is None else v5[0],
             height_5=None if v5 is None else v5[1],spread_C=spread[0],spread_height=spread[1],
             stable=bool(valid and spread[0]<=.02 and spread[1]<=.01*v[1]))
    return out

def confirmed(x,v):
    p=peak(x,v)
    ds=v[:,:,1]-v[:,:,0]
    d=ds[0]
    u=np.maximum(1e-16,abs(ds-d).max(axis=0))
    j=np.argmax(d)
    def compare(c):
        k=list(x).index(c)
        return d[j]-d[k],3*(u[j]+u[k])
    tests={str(c):compare(c) for c in (.55,.6,.7)}
    persisted=all(.55<x[t.argmax()]<.7 and t.max()>max(t[list(x).index(c)] for c in (.55,.7)) for t in ds)
    passed=p["interior"] and persisted and all(tests[str(c)][0]>tests[str(c)][1] for c in (.55,.7))
    return dict(persisted=persisted,confirmed=passed,gaps_and_3u=tests,above_060=tests["0.6"][0]>tests["0.6"][1])

def diagnostics(cs,y):
    a,b=y.T
    D=(b-a)/(b+a)
    def slope(t): return (D[cs.index(t)]-D[cs.index(-t)])/(2*t)
    return b[cs.index(1)]/a[cs.index(1)],(4*slope(h)-slope(2*h))/3

def radial():
    d=np.loadtxt('results/born.csv',delimiter=',',skiprows=1).reshape(len(allspins),len(omega),2,4,9)
    assert np.isfinite(d).all()
    assert np.all(d[...,0]==np.array(allspins)[:,None,None,None]) and np.all(d[...,1]==omega[None,:,None,None])
    assert np.all(d[...,2]==np.array([.02,.01])[:,None]) and np.all(d[...,3]==[32,64,192,384])
    y=d[...,4:6]
    assert (y>0).all()
    swap=max(np.max(abs(y[allspins.index(c)]/y[allspins.index(-c),...,::-1]-1)) for c in [0,h,2*h,4*h,1])
    weak=[]
    for t in read("../phase4/results/measurements.csv"):
        if (t["n"],t["m_max"],t["R"],t["span"],t["T"])!=("32","3","32","34","320"): continue
        e=float(t["epsilon"])
        a,b=y[allspins.index(1),8,1,0]*e**2
        A,B=float(t["1_to_-1"]),float(t["-1_to_1"])
        weak.append(dict(epsilon=e,A_2D=A,B_2D=B,A_Born=a,B_Born=b,
                         err_A=a/A-1,err_B=b/B-1,K_2D=B/A,K_Born=b/a))
    assert len(weak)==6 and weak[0]["epsilon"]==.0125
    metrics=dict(balance=d[...,8].max(),step=abs(y[:,:,0]/y[:,:,1]-1).max(),
                 cut=abs(y[:,:,1,2]/y[:,:,1,3]-1).max(),swap=swap,
                 weak=max(abs(weak[0][k]) for k in ("err_A","err_B")))
    metrics["ok"]=all(metrics[k]<=lim for k,lim in zip(("balance","step","cut","swap","weak"),(1e-5,.001,.001,1e-8,.01)))
    # The full spin and frequency grid is fixed without reading the 2D measurements.
    return y[:,:,1,-1]*.1**2,weak,metrics

def compare(variants,born,cs=allspins):
    records,peaks,tests=[],[],[]
    positive=np.array(cs)>=0
    x=np.array(cs)[positive]
    ref={(r['R'],float(r['C']),float(r['w'])):r for r in read("../phase7/results/transfers.csv")}
    old_err=0.
    for R,v in variants.items():
        for i,w in enumerate(omega):
            val=v[:,:,i]
            delta=val[:,:,1]-val[:,:,0]
            unc=np.maximum(1e-16,abs(val-val[0]).max(axis=0))
            ud=np.maximum(1e-16,abs(delta-delta[0]).max(axis=0))
            for j,c in enumerate(cs):
                a,b=val[0,j]
                if c in controls:
                    t=ref[R,c,w]
                    old_err=max(old_err,*(abs(m/float(t[k])-1) for k,m in zip('ABK',[a,b,b/a])))
                valid=bool((val[0,j]>3*unc[j]).all() and (unc[j]<=.01*val[0,j]).all())
                records.append(dict(R=R,w=w,C=c,A=a,B=b,delta=b-a,S=b+a,D=(b-a)/(b+a),K=b/a,
                                    u_A=unc[j,0],u_B=unc[j,1],u_delta=ud[j],resolved=valid))
            peaks.append(dict(R=R,w=w,**peak(x,val[:,positive])))
            if R!='inf': continue
            rad=born[:,i]
            gpu=peaks[-1]
            pred=peak(x,rad[None,positive])
            K,s=diagnostics(cs,val[0])
            k,t=diagnostics(cs,rad)
            K_err=abs(k/K-1)
            s_err=abs(t/s-1)
            located=gpu["interior"] and pred["interior"] and gpu["C_fit"] is not None and pred["C_fit"] is not None
            diff=abs(pred["C_fit"]-gpu["C_fit"]) if located else None
            rel=abs(pred["height_fit"]/gpu["height_fit"]-1) if located else None
            tests.append(dict(w=w,K_gpu=K,K_Born=k,K_err=K_err,s_gpu=s,s_Born=t,s_err=s_err,
                C_gpu=gpu["C_fit"],C_Born=pred["C_fit"],diff_C=diff,
                peak_gpu=gpu["height_fit"],peak_Born=pred["height_fit"],peak_err=rel,
                match=bool(located and diff<=.03 and rel<=.05 and K_err<=.02 and s_err<=.02)))
    return records,peaks,tests,old_err

def quality(raw,energy):
    data={}
    for n in (16,32):
        batch=[r for r in raw if r["n"]==n]
        pulses=[r for r in energy if r['n']==n]
        v={k:max(t[k] for t in batch) for k in ("closure","cond","leakage","spectral")}
        v["energy"]=max(t["max_abs"] for t in pulses)
        v["over_reference"]=sum(t["max_abs"]>.001 for t in pulses)
        data[n]=v
    a=data[32]
    data["ok"]=all(data[n]['closure']<=1e-9 and data[n]['cond']<1e5 for n in (16,32)) and (
        a["leakage"]<=1e-4 and a["spectral"]<=.0005 and a["energy"]<=.001)
    return data

def save(name,data,check):
    f=Path("results")/name
    if check:
        if f.read_text()!=data: raise ValueError(f"Mismatch in {name}")
    else: f.write_text(data)

def overlap_check(born):
    z=np.loadtxt("results/overlap.csv",delimiter=',',skiprows=1)
    assert np.all(z[:,0]==allspins) and np.isfinite(z).all()
    y=born[:,8]
    err=abs((z[:,2]/z[:,1])**2/(y[:,1]/y[:,0])-1)
    def ds(t):
        return np.log(z[allspins.index(t),2]/z[allspins.index(-t),2])/t
    return dict(max_relative_K=err.max(),s_log=(4*ds(h)-ds(2*h))/3)

def rates(grid,born):
    # The two logarithmic changes add exactly on each interval.
    rows=[]
    for label,y in [("GPU_inf",grid["inf"][0,:,8]),("Born",born[:,8])]:
        a,b=y.T
        S=b+a
        D=(b-a)/S
        for l,r in [(.625,.6375),(.6375,.65)]:
            i,j=allspins.index(l),allspins.index(r)
            def rate(f): return np.log(f[j]/f[i])/(r-l)
            assert abs(rate(S)+rate(D)-rate(b-a))<1e-12
            rows.append(dict(model=label,C_lo=l,C_hi=r,log_S=rate(S),log_D=rate(D),log_delta=rate(b-a)))
    return rows

def main(check):
    born,weak,rad=radial()
    grid,raw,energy,old,prev=samples(allspins)
    assert len(energy)==112 and len(raw)==14*2*2*33*11
    records,peaks,tests,error=compare(grid,born)
    assert len(records)==2178 and len(peaks)==66 and len(tests)==33
    assert np.all(omega==[r['w'] for r in tests]) and omega[8]==.7
    x=np.array([c for c in allspins if c>=0])
    q=quality(raw,energy)
    inherited=quality(old,prev)
    valid=all(t["resolved"] for t in records)
    sign=all(t["delta"]>0 for t in records if t["C"]>0)
    primary={}
    for R,v in grid.items():
        p=next(t for t in peaks if t["R"]==R and t["w"]==.7)
        primary[R]={**p,**confirmed(x,v[:,np.array(allspins)>=0,8])}
    ok=all([q["ok"],inherited["ok"],rad["ok"],valid,sign,error<=1e-8])
    report=dict(new_runs=len(energy),old_runs=len(prev),quality=q,prior_quality=inherited,
        overlap=overlap_check(born),old_max_relative=error,resolved=valid,positive_delta=sign,radial=rad,controls_ok=ok,primary=primary,
        interior={R:sum(p['interior'] for p in peaks if p['R']==R) for R in grid},
        peak_confirmed=ok and all(p["confirmed"] for p in primary.values()),
        stable_vertex=ok and all(p["stable"] for p in primary.values()),
        born_primary=tests[8],born_matches=sum(t["match"] for t in tests))
    for name,table in [("measurements",raw),("energy",energy),("transfers",records),
                       ("peaks",peaks),("comparison",tests),("weak",weak),("rates",rates(grid,born))]:
        assert all(np.isfinite(v) for r in table for v in r.values() if v is not None and not isinstance(v,str))
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=list(table[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
        save(name+".csv",buf.getvalue(),check)
    result=json.dumps(report,indent=2,allow_nan=False,default=lambda x:x.item())+"\n"
    save("summary.json",result,check)
    print(result,end="")
    if not ok: sys.exit("Check numerical controls")

if __name__=="__main__": main("--check" in sys.argv)
