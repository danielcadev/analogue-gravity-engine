"""Validate the saved GPU baseline first. No fit or GPU code is used here."""
import csv,io,json,sys
from pathlib import Path
import numpy as np

freq=[i/40 for i in range(20,53)]
h=1/160
small=(-2*h,-h,0,h,2*h)
eps=.10
def rows(path):
    with open(path) as f: return list(csv.DictReader(f))

def slope(get):
    def d(t): return (get(t)-get(-t))/(2*t)
    return (4*d(h)-d(2*h))/3

def gpu():
    meas={(float(r["w"]),float(r["C"]),r["R"]):r for r in rows("../phase8/results/transfers.csv")}
    sc={(float(r["w"]),r["R"]):r for r in rows("../phase7/results/scaling.csv")}
    prior={float(r["w"]):r for r in rows("../phase8/results/comparison.csv")}
    def contrast(w,c,R):
        t=meas[w,c,R]
        a,b=float(t["A"]),float(t["B"])
        return (b-a)/(a+b)
    errors=[]
    for R in ["64","inf"]:
        for w in freq:
            s=slope(lambda c: contrast(w,c,R))
            errors.append(abs(s/float(sc[w,R]["s"])-1))
            if R=="inf": errors.append(abs(s/float(prior[w]["s_gpu"])-1))
    if max(errors)>1e-8: raise ValueError("GPU baseline mismatch")
    return meas,sc,prior,max(errors)

def amplitudes():
    data=rows("results/amplitudes.csv")
    assert len(data)==(33*5+4)*8
    coefficients={}
    for t in data:
        assert all(np.isfinite(float(val)) for val in t.values())
        def z(name): return complex(float(t[name+"_re"]),float(t[name+"_im"]))
        key=(float(t["w"]),float(t["C"]),float(t["dr"]),int(t["R"]))
        coefficients[key]=np.array([[z("A1"),z("A3")],[z("B1"),z("B3")]])
    assert len(coefficients)==len(data)
    return coefficients,max(float(t["balance"]) for t in data)

def observables(y,e=eps):
    u,v=y.T
    a,b=abs(u)**2
    p,q=2*(u.conj()*v).real
    A,B=e**2*(a+e**2*p),e**2*(b+e**2*q)
    AA,BB=abs(e*u+e**3*v)**2
    d0=(b-a)/(a+b)
    d2=((q-p)-d0*(p+q))/(a+b)
    return np.array([d0,d0+e**2*d2,(B-A)/(B+A),(BB-AA)/(BB+AA),A,B])

def evaluate(y,sc,ref):
    out=[]
    for w in freq:
        def estimate(step,r):
            return slope(lambda c: observables(y[w,c,step,r])[:4])
        linear,s,ratio,squared=estimate(.01,384)
        s_fine=estimate(.005,384)[1]
        s_short=estimate(.01,192)[1]
        s64=estimate(.01,64)[1]
        target=float(sc[w,"inf"]["s"])
        ug=float(sc[w,"inf"]["u_s"])
        u=max(abs(s_fine-s),abs(s_short-s))
        e=abs(s/target-1)
        out.append(dict(w=w,s_GPU=target,u_GPU=ug,s_linear=linear,s_cubic=s,
            err_linear=abs(linear/target-1),err_cubic=e,passed=bool(e<=.02),
            s_fine=s_fine,s_R192=s_short,u_cubic=u,
            err_margin=e+3*(u+ug)/abs(target),s_R64=s64,err_R64=abs(s64/float(sc[w,"64"]["s"])-1),
            s_ratio=ratio,err_ratio=abs(ratio/target-1),s_squared=squared,err_squared=abs(squared/target-1),
            linear_control=abs(linear/float(ref[w]["s_Born"])-1)))
    return out

def secondary(y,meas):
    out=[]
    def record(r,c,e,a,b):
        u=y[.7,c,.01,r]
        p,q=e**2*abs(u[:,0])**2
        A,B=observables(u,e)[-2:]
        out.append(dict(R_cpu=r,C=c,epsilon=e,A_GPU=a,B_GPU=b,A_first=p,B_first=q,
                        A_corrected=A,B_corrected=B,K_GPU=b/a,K_first=q/p,K_corrected=B/A,
                        delta_GPU=b-a,delta_first=q-p,delta_corrected=B-A))
    for t in rows('../phase8/results/weak.csv'):
        record(32,1,float(t["epsilon"]),float(t["A_2D"]),float(t["B_2D"]))
    for c in (.625,.6375,.65,1):
        t=meas[.7,c,"inf"]
        record(384,c,eps,float(t["A"]),float(t["B"]))
    return out

def save(file,text,check):
    name=Path("results")/file
    if check:
        if text!=name.read_text(): raise ValueError(f"Mismatch in {file}")
    else: name.write_text(text)

def main(check):
    meas,sc,prior,gpu_err=gpu()
    y,bal=amplitudes()
    table=evaluate(y,sc,prior)
    more=secondary(y,meas)
    for name,body in [("slopes.csv",table),("secondary.csv",more)]:
        assert all(np.isfinite(list(t.values())).all() for t in body)
        f=io.StringIO()
        writer=csv.DictWriter(f,fieldnames=list(body[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(body)
        save(name,f.getvalue(),check)
    prev={(float(r["w"]),float(r["C"]),int(r["R"])):r for r in rows("../phase8/results/born.csv") if float(r["dr"])==.01}
    mirror=0.
    baseline=0.
    physical=True
    for (w,c,step,r),a in y.items():
        v=observables(a)
        physical &= bool((abs(v[:4])<=1).all() and (v[4:]>0).all() and (v[4:]<1).all())
        if c in small:
            reverse=observables(y[w,-c,step,r])[4:][::-1]
            mirror=max(mirror,abs(v[4:]/reverse-1).max())
        if step==.01:
            old=prev[w,c,r]
            for channel,amp in zip(("A_over_e2","B_over_e2"),a[:,0]):
                baseline=max(baseline,abs(abs(amp)**2/float(old[channel])-1))
    def peak(key): return max(t[key] for t in table)
    step=max(abs(t["s_fine"]/t["s_cubic"]-1) for t in table)
    cut=max(abs(t["s_R192"]/t["s_cubic"]-1) for t in table)
    metrics=dict(balance=bal,mirror=mirror,step=step,cut=cut,linear_s=peak("linear_control"),
                 linear_flux=baseline,gpu_reconstruction=gpu_err)
    passed=physical and bal<=1e-5 and mirror<=1e-8 and peak("linear_control")<=1e-6 and max(step,cut)<=.001
    tests={}
    for key in ("linear","cubic","margin","R64","ratio","squared"):
        col="err_"+key
        tests[key]=dict(within=sum(bool(t[col]<=.02) for t in table),max_relative=peak(col),
                        worst_w=max(table,key=lambda t:t[col])["w"],
                        mean_relative=np.mean([t[col] for t in table]))
    summary=dict(samples=len(table),amplitude_rows=len(y),quality=metrics,physical=physical,
                 controls_ok=passed,tests=tests,improved=sum(bool(t["err_cubic"]<t["err_linear"]) for t in table),
                 goal_met=bool(passed and tests["cubic"]["within"]==len(table)==33))
    report=json.dumps(summary,indent=2,allow_nan=False,default=lambda x:x.item())+"\n"
    save("summary.json",report,check)
    print(report,end="")
    if not passed: sys.exit("Check numerical controls")

if __name__=="__main__": main("--check" in sys.argv)
