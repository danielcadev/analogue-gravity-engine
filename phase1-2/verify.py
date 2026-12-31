"""Recompute all physical and parity tests from raw fields, independent of timing."""
from pathlib import Path
import csv, io, json, sys
import numpy as np
from run import CASES, selection

R=Path("results")
checks={}
def test(label,condition):
    checks[label]=bool(condition)
    if not condition: print("FAIL",label)

def output(filename,content):
    if "--check" in sys.argv:
        if (R/filename).read_text()!=content:
            raise SystemExit(f"Numerical replay differs from saved {filename}")
    else:
        (R/filename).write_text(content)

def save(filename,labels,matrix):
    buf=io.StringIO()
    np.savetxt(buf,matrix,delimiter=",",header=labels,comments="",fmt="%.17g")
    output(filename,buf.getvalue())

def peak(x):
    return float(np.max(np.abs(x)))

def fields(device,name):
    return np.memmap("work/"+device+"_"+name+".bin","<f8",mode="r")

def load(device,name):
    data=fields(device,name)
    n=CASES[name]
    causal=n==160
    a=64 if causal else 8*n//5
    count=1601 if causal else 5121
    cut=count*5*3*a
    trace=data[:cut].reshape(count,5,3,a)
    snaps=data[cut:].reshape(11 if causal else 33,321 if causal else 8*n+1,3,a)
    test(device+" "+name+" finite",np.isfinite(data).all())
    ids=[0,16,80,160,320] if causal else [0,n//2,7*n//2,11*n//2,8*n]
    test(device+" "+name+" sampling",np.array_equal(trace[::160],snaps[:,ids,:,:]))
    return trace,snaps

def simpson(n,dx):
    assert n%2==1 and n>=3
    weights=np.full(n,2.)
    weights[1::2]=4.
    weights[[0,-1]]=1.
    return weights*(dx/3)

def causal(device):
    inside,_=load(device,"inside")
    outside,_=load(device,"outside")
    t=np.arange(1601)/640.
    inner=peak(inside[:,1,0])
    outer=peak(outside[:,3,0])
    leak=peak(inside[:,3,0])/outer
    measured=float(t[np.argmax(abs(outside[:,3,0,0]))])
    expected=0.3+np.log(2.5)
    test(device+" trapped",leak<1.e-5 and inner>.1 and outer>.1)
    test(device+" outward ray",abs(measured-expected)<=.08)
    save(device+"_causal.csv","t,in_r06,in_r10,in_r15,out_r06,out_r10,out_r15",
         np.column_stack([t,inside[:,1:4,0,0],outside[:,1:4,0,0]]))
    return dict(inner=inner,outer=outer,leak=leak,t_peak=measured,t_ray=expected)

def pu(data,r):
    plus,minus,L=np.moveaxis(data,-2,0)
    P,Q=(plus+minus)*.5,(minus-plus)*.5
    return P,Q,L,P+Q/r-L/(r*r)

def balance(device,n,trace,snaps):
    ports=np.array([.5,1,4,6,8.5])
    r=ports[:,None]
    P,Q,L,U=pu(trace,r)
    flux=2*np.pi*np.mean((-P-r*Q)*U,axis=-1)
    # Cumulative Simpson samples in consecutive pairs.
    integ=0.025/3*(flux[:-1:2]+4*flux[1::2]+flux[2::2])
    integrated=np.vstack((np.zeros(5),np.cumsum(integ,axis=0)[79::80]))
    norm=simpson(len(trace),.025)@np.maximum(-flux[:,-1],0)
    test(device+str(n)+" positive input",norm>0)
    radii=.5+np.arange(snaps.shape[1])[:,None]/n
    P,Q,L,U=pu(snaps,radii)
    density=2*np.pi*np.mean(radii*(P*U-.5*(P*P-Q*Q-(L/radii)**2)),axis=-1)
    rows=[]
    errors=[]
    for left,right in [(0,4),(1,4),(1,3)]:
        a=int(n*(ports[left]-.5))
        b=int(n*(ports[right]-.5))+1
        E=density[:,a:b]@simpson(b-a,1./n)
        A,B=integrated[:,left],integrated[:,right]
        residual=(E-E[0]+B-A)/norm
        errors.append(peak(residual))
        rows.extend(zip(np.arange(33)*4,np.full(33,ports[left]),np.full(33,ports[right]),
                        E,A,B,np.full(33,norm),residual))
    save(f"{device}_{n}_energy.csv","t,left,right,E,integral_left,integral_right,scale,residual",rows)
    if n==80: test(device+" energy",max(errors)<=.001)
    return errors,np.asarray(rows)[:,-1],integrated[-1]/norm

def fourier(trace,ref,stop):
    times=np.arange(stop*40+1)*.025
    modes=np.fft.rfft(trace[:len(times),1:4],axis=-1,norm="forward")[...,:3]
    result=np.empty((len(ref),3,3),complex)
    for m in (1,2,-1):
        inds=ref["m"]==m
        wave=modes[...,abs(m)].reshape(len(times),9)
        if m<0: wave=wave.conj()
        projection=np.exp(1j*np.outer(ref["w"][inds],times))*simpson(len(times),.025)
        result[inds]=(projection@wave).reshape(-1,3,3)
    return result

def separate(amps,ref,r,res=400):
    m,w=ref["m"],ref["w"]
    P,Q,L,U=pu(amps[:,{4:1,6:2}[r],:,None],r)
    P,Q,L,U=[a[:,0] for a in (P,Q,L,U)]
    # At a fixed port an overall radial phase cancels in every power.
    phi=1j*U/w
    H=np.sqrt(r)*phi
    dH=np.sqrt(r)*(Q+P/r+(1-1/r**2)*phi/(2*r))
    key=f"{r}_{res}"
    h=ref["hr"+key]+1j*ref["hi"+key]
    d=ref["dr"+key]+1j*ref["di"+key]
    den=h.conj()*d-d.conj()*h
    inc=(H*d-dH*h)/den
    out=(dH*h.conj()-H*d.conj())/den
    Fin=w*np.imag(h.conj()*d)*abs(inc)**2
    Fout=w*np.imag(h.conj()*d)*abs(out)**2
    F=np.real((-P-r*Q)*U.conj())
    Ph,Qh,Lh,Uh=[a[:,0] for a in pu(amps[:,0,:,None],1)]
    Fh=np.real((-Ph-Qh)*Uh.conj())
    Gpred=-(1-m/w)*abs(Lh/(1j*m*inc))**2
    return np.array([Fout/Fin-1,F/Fin,Fh/Fin,Gpred,Fin,Fout,F,Fh]).T

def grid(device,n,ref):
    trace,snaps=load(device,"s"+str(n))
    err,residuals,fluxes=balance(device,n,trace,snaps)
    m,w,exact=ref["m"],ref["w"],ref["G400"]
    full=fourier(trace,ref,128)
    early=fourier(trace,ref,96)
    label=device+" "+str(n)
    records=[]
    numbers=[residuals,fluxes]
    summary={}
    for r in (6,4):
        vals=separate(full,ref,r)
        G,F,Fh,analytic,Fin,Fout,net,hor=vals.T
        G96=separate(early,ref,r)[:,0]
        G200=separate(full,ref,r,200)[:,0]
        numbers.append(vals[:,:4].ravel())
        stats=dict(maxerr=peak(G-exact),rms=float(np.sqrt(np.mean((G-exact)**2))),
                   horizon=peak(G-Fh),wronskian=peak(G-analytic),current=peak(F-Fh),
                   threshold=peak(G[w==m]),tail=peak(G-G96),port_refinement=peak(G-G200),
                   min_input=float(Fin.min()))
        for k in (1,2):
            q=np.argmax(np.where(m==k,G,-np.inf))
            stats["peak"+str(k)]=[float(w[q]),float(G[q])]
        rows=np.column_stack((m,w,np.full(len(w),r),exact,G,G-exact,Fin,Fout,net,hor,F,Fh,
                              analytic,G96,G200))
        records.append(rows)
        test(label+f" r{r} physical input",np.isfinite(rows).all() and Fin.min()>0)
        if n==80:
            test(label+f" r{r} sign",np.all(G[w<m]>0) and np.all(G[w>m]<0))
            for k in ("maxerr","horizon","wronskian","current","threshold","tail"):
                test(label+f" r{r} "+k,stats[k]<=(.001 if k=="threshold" else .002))
            test(label+f" r{r} peaks",abs(stats["peak1"][1]-.212)<=.006 and
                                    abs(stats["peak2"][1]-.047)<=.006)
        summary[str(r)]=stats
    save(f"{device}_{n}_spectrum.csv",
         "m,w,r,G_ODE,G,G_minus_ODE,Fin,Fout,F,FH,F_Fin,FH_Fin,G_transmitted,G96,G_port200",
         np.vstack(records))
    pair=peak(records[0][:,4]-records[1][:,4])
    if n==80: test(label+" two ports",pair<=.002)
    return dict(ports=summary,energy=err,port_delta=pair,fluxes=fluxes.tolist()),np.concatenate(numbers)

def radial_reference():
    ref=np.genfromtxt(R/"radial.csv",delimiter=",",names=True)
    cases=[(m,k/40.) for m,indices in ((1,range(16,53)),(2,range(40,93)),(-1,range(20,51,10)))
           for k in indices]
    test("94 prescribed frequencies",list(zip(ref["m"],ref["w"]))==cases)
    test("finite ODE",all(np.isfinite(ref[k]).all() for k in ref.dtype.names))
    shift=peak(ref["G400"]-ref["G200"])
    wr=max(peak(ref["W400"]),peak(ref["W200"]))
    test("ODE step",shift<=5e-7)
    test("ODE Wronskian",wr<=5e-7)
    maxima=[]
    for m,reference in [(1,.212),(2,.047)]:
        subset=ref[ref["m"]==m]
        p=subset[np.argmax(subset["G400"])]
        maxima.append([float(p["w"]),float(p["G400"])])
        test("ODE BCL m="+str(m),abs(p["G400"]-reference)<=.006)
    return ref,dict(max_step=shift,max_wr=wr,peaks=maxima)

def timing(device):
    with (R/(device+".csv")).open() as fp:
        rows=list(csv.DictReader(fp))
    test(device+" timing cases",len(rows)==20 and {r["case"] for r in rows}==set(CASES))
    out={}
    if device=="cpu":
        with (R/"pilots.csv").open() as fp: pilots=list(csv.DictReader(fp))
        test("pilot count",len(pilots)==48)
        for n in (20,40,80):
            for t in (2,4,8,16):
                runs=[a for a in pilots if a["case"]==f"s{n}" and int(a["threads"])==t]
                test(f"pilot {n} {t}",[int(a["repeat"]) for a in runs]==[0,1,2,3] and
                     all(int(a["steps"])==2048 and float(a["resident_s"])>0 for a in runs))
    for case,n in CASES.items():
        runs=[a for a in rows if a["case"]==case]
        warm=0 if n==160 else 1
        repeat=[1] if n==160 else list(range(6))
        test(device+" timing "+case,[int(a["repeat"]) for a in runs]==repeat and
             all(int(a["steps"])==(1600 if n==160 else (2048 if i==0 else 512*n)) and
                 int(a["angles"])==(64 if n==160 else 8*n//5) and
                 int(a["threads"])==(selection(case) if device=="cpu" else 0) and
                 0<float(a["resident_s"])<=float(a["with_copy_s"])<np.inf for i,a in enumerate(runs)))
        if n==160: continue
        stat={"threads":int(runs[0]["threads"])}
        for k in ("resident_s","with_copy_s"):
            x=[float(a[k]) for a in runs[warm:]]
            stat[k]=dict(median=float(np.median(x)),min=min(x),max=max(x),
                         mad=float(np.median(np.abs(np.asarray(x)-np.median(x)))))
        out[n]=stat
    return out

def verify(devices):

    ref,ode=radial_reference()
    result={"reference":ode}
    numeric={}
    for device in devices:
        c=causal(device)
        t=timing(device)
        print(device, "causal",c)
        table={}
        for n in (20,40,80):
            row,numeric[device,n]=grid(device,n,ref)
            table[n]=row
            print(device,n,"G_RMS",row["ports"]["6"]["rms"],"balance",max(row["energy"]))
        e=[row["ports"]["6"]["rms"] for row in table.values()]
        p=np.log2(np.array(e[:-1])/e[1:])
        test(device+" convergence",np.all(p>=2.5))
        result[device]=dict(causal=c,grids=table,order=p.tolist(),times=t)
    if "gpu" in devices:
        gpu=(R/"hip.txt").read_text()
        test("GPU and ROCm",all(x in gpu for x in ["gfx1200","9060 XT","rocm-7.2.0"]))
        pairs={}
        for name,n in CASES.items():
            a,b=fields("cpu",name),fields("gpu",name)
            bits=int(np.count_nonzero(a.view("u8")!=b.view("u8")))
            field_error=peak(a-b)/peak(a)
            test("fields "+name,field_error<=1e-9)
            pair=dict(exact=bits==0,unequal_words=bits,doubles=len(a),field_error=field_error)
            if n!=160:
                obs=peak(numeric["cpu",n]-numeric["gpu",n])
                test("observables "+name,obs<=1e-9)
                pair["observables_error"]=obs
                for key in ("resident_s","with_copy_s"):
                    pair["ratio_"+key]=(result["cpu"]["times"][n][key]["median"]/
                                         result["gpu"]["times"][n][key]["median"])
            print(name,pair)
            pairs[name]=pair
        result["comparison"]=pairs
    result["tests"]=checks
    filename="summary.json" if "gpu" in devices else "phase1.json"
    output(filename,json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(sum(checks.values()),"/",len(checks),"tests")
    if not all(checks.values()): raise SystemExit(1)

if __name__=="__main__":
    if not __debug__: raise SystemExit("omit -O when verifying")
    if sys.argv[1:] not in ([],["--cpu"],["--check"]): raise SystemExit("verify.py [--cpu|--check]")
    verify(["cpu"] if "--cpu" in sys.argv else ["cpu","gpu"])
