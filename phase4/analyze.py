"""Reconstruct the four transfers and check the frozen rules in ../METHODS.md."""
import csv, io, json, sys
from pathlib import Path
import numpy as np
from simulate import cases, jobs, modes, omega, path, radii, simpson, windows

channels=["1_to_-1","-1_to_1","1_to_3","3_to_1"]
orders=np.arange(-5,6)
base=np.loadtxt("results/basis.txt").reshape(11,7,7)[:,::-1]
assert (base[...,0]==orders[:,None]).all() and (base[...,2]==radii).all()
assert (base[...,1]==omega).all()
z=base[...,3]+1j*base[...,4]
dz=base[...,5]+1j*base[...,6]
assert np.max(abs((z.conj()*dz).imag/omega-1))<1e-7

def energy(E,f):
    assert E.shape==(81,) and f.shape==(6401,10)
    scale=np.maximum(-f[:,-1],0)@simpson(len(f),.05)
    assert scale>0
    integral=np.cumsum(.05/3*(f[:-1:2]+4*f[1::2]+f[2::2]),axis=0)[39::40]
    res=(E[1:]-E[0]+integral[:,-1]-integral[:,0])/scale
    peak=int(abs(res).argmax())
    return dict(t_peak=4*(peak+1),max_abs=abs(res[peak]),final=res[-1],incoming=scale)

def measure(ft,m,i):
    R=radii[i]
    U,J=ft[:,i+2]
    H=1j*np.sqrt(R)*U/omega
    dH=np.sqrt(R)*J+(1-1/R**2)*H/(2*R)
    h=np.ones((len(H),1),complex)
    d=1j*omega*h
    h[orders,0],d[orders,0]=z[:,i],dz[:,i]
    wr=(h.conj()*d).imag
    factor=np.sqrt(omega*wr)/(2j*wr)
    A=(H*d-dH*h)*factor
    B=(h.conj()*dH-d.conj()*H)*factor
    inputs=[1,-1,3] if 3 in m else [1,-1]
    unit=(np.array(m)[:,None]==inputs).astype(float)
    c=np.linalg.solve(A[m],unit)
    inc,out=A@c,B@c
    assert np.max(abs(inc[m]-unit))<1e-10
    fin=(abs(inc)**2).sum(axis=0)
    eta=abs(out)**2/fin
    G=eta.sum(axis=0)-1
    def flux(j,r):
        U,J=ft[:,j]
        return -r*((U@c).conj()*(J@c)).real.sum(axis=0)/fin
    direct=flux(i+2,R)
    inside=flux(1,.75)
    outside=np.ones(len(H),bool)
    outside[m]=False
    data=dict(cond=np.linalg.cond(A[m]),closure=max(abs(G-direct)),
              leakage=max((abs(inc[outside])**2).sum(axis=0)/fin),
              spectral=max(abs(direct-inside)[:2]),G1=G[0],Gm1=G[1])
    data.update(zip(channels,[eta[-1,0],eta[1,1],eta[3,0]]))
    if 3 in m:
        data.update(K=eta[1,1]/eta[-1,0],**{channels[3]:eta[1,2]})
    else:
        data["cross"]=max(np.delete(eta[:,j],k).sum() for j,k in enumerate(inputs))
    assert np.isfinite(list(data.values())).all()
    return data

def reconstruct():
    signals,balances,rows={},{},{}
    for n,L,j,k in jobs():
        with np.load(path(n,L,j,k)) as fp:
            U,J,E,f=[fp[name] for name in ("U","J","E","flux")]
        assert U.shape==J.shape==(2,10,2*n)
        assert all(np.isfinite(x).all() for x in (U,J,E,f))
        signals[n,L,j,k]=np.fft.fft([U,J],axis=-1,norm="forward")
        balances[n,L,j,k]=dict(n=n,span=L,epsilon=j/80,k=k,**energy(E,f))
    assert len(balances)==58
    groups=[(n,34,j,False) for n in (16,32) for j in cases]+[(32,34,8,True),(32,40,8,False)]
    for n,L,j,extended in groups:
        m=modes(j,extended)
        ft=np.stack([signals[n,L,j,k] for k in m],axis=-1)
        for w,T in enumerate(windows):
            for i,R in enumerate(radii):
                rows[n,L,j,extended,T,R]=dict(n=n,span=L,epsilon=j/80,m_max=max(m),T=T,R=R,
                                               **measure(ft[:,w],m,i))
    return rows, list(balances.values())

def fit(rows,n,T,R):
    e=np.array(cases[1:])/80
    x=np.log(e)
    for key in channels:
        y=np.array([rows[n,34,j,False,T,R][key] for j in cases[1:]])
        assert (y>0).all()
        p,a=np.polyfit(x,np.log(y),1)
        q=y/e**2
        spread=q.max()/q.min()-1
        yield dict(n=n,T=T,R=R,channel=key,p=p,a=a,q_min=q.min(),q_max=q.max(),
                   spread=spread,compatible=bool(abs(p-2)<=.01 and spread<=.01))

def compare(rows):
    refs={}
    with open("../phase3/results/transfer.csv") as f:
        for rec in csv.DictReader(f):
            if rec["case"] in ("Q5","Q10"):
                j=4 if rec["case"]=="Q5" else 8
                refs[j,rec["input"]+"_to_"+rec["output"]]=float(rec["n64"])
    sensitivity=[]
    asym=[]
    for j in cases[1:]:
        for R in radii:
            ref=rows[32,34,j,False,320,R]
            tests=dict(grid=rows[16,34,j,False,320,R],time=rows[32,34,j,False,272,R])
            if j==8:
                tests.update(truncation=rows[32,34,j,True,320,R],boundary=rows[32,40,j,False,320,R])
            # Additional diagnostic: combine the shorter window with each other control.
            combined=[rows[16,34,j,False,272,R]]
            if j==8:
                combined.extend([rows[32,34,j,True,272,R],rows[32,40,j,False,272,R]])
            for ch in channels:
                v=ref[ch]
                changes={k:abs(test[ch]/v-1) for k,test in tests.items()}
                changes["combined"]=max(abs(x[ch]/v-1) for x in combined)
                if j in (4,8) and R==12:
                    changes["phase3"]=abs(refs[j,ch]/v-1)
                sensitivity.append(dict(epsilon=j/80,R=R,channel=ch,eta=v,**changes))
            K=ref["K"]
            delta={k:abs(test["K"]-K) for k,test in tests.items()}
            three_u=3*max(delta.values())
            delta["combined"]=max(abs(x["K"]-K) for x in combined)
            shift=abs(K/rows[32,34,j,False,320,32]["K"]-1)
            asym.append(dict(epsilon=j/80,R=R,K=K,**delta,three_u=three_u,
                             margin=K-1-three_u,change_vs_32=shift))
    return sensitivity,asym

def summary(rows,balances,fits,sensitivity,asym):
    allrows=list(rows.values())
    fine=[r for r in allrows if r["n"]==32]
    circ=rows[32,34,0,False,320,32]["G1"]
    def peak(ls,k): return max(x[k] for x in ls if k in x)
    def errors(n):
        part=[r for r in allrows if r["n"]==n]
        return dict(energy=peak([r for r in balances if r["n"]==n],"max_abs"),
                    spectral=peak(part,"spectral"),leakage=peak(part,"leakage"),
                    cross=peak(part,"cross"))
    grid={str(n):errors(n) for n in (16,32)}
    cond,closure=peak(allrows,"cond"),peak(allrows,"closure")
    relative={k:peak(sensitivity,k) for k in ("grid","time","boundary","truncation","phase3")}
    main=grid["32"]
    checks=dict(condition=cond<1e5,closure=closure<=1e-9,circular_cross=main["cross"]<1e-16,
                circular_gain=abs(circ-.21238)<=1e-4,leakage=main["leakage"]<=1e-4,
                spectral=main["spectral"]<=.0005,energy=main["energy"]<=.001,
                **{k:v<=.01 for k,v in relative.items()})
    far=[r for r in asym if r["R"]>=24]
    far_shift=max(r["change_vs_32"] for r in far)
    kmin=min(r["K"] for r in allrows if "K" in r)
    margin=min(r["margin"] for r in far)
    fit32={f["channel"]:f["compatible"] for f in fits if f["R"]==32 and f["n"]==32 and f["T"]==320}
    assert len(fine)==126 and len(allrows)==224 and len(asym)==42 and len(fits)==112
    return dict(runs=len(balances),G_circular=circ,max_condition=cond,max_closure=closure,
                max_errors=grid,max_relative_eta=relative,
                coarse_energy_above_1e_3=sum(1 for r in balances if r["n"]==16 and r["max_abs"]>.001),
                checks={k:bool(v) for k,v in checks.items()},valid=all(checks.values()),
                quadratic_R32=fit32,all_fits_pass=all(f["compatible"] for f in fits),
                max_combined_eta=peak(sensitivity,"combined"),max_combined_3dK_far=3*peak(far,"combined"),
                K_min_all=kmin,K_R32=[r["K"] for r in asym if r["R"]==32],
                max_3u_far=peak(far,"three_u"),min_margin_far=margin,
                asymmetry_persists=bool(kmin>1 and margin>0),
                max_shift_far=far_shift,stable_to_1pct=bool(far_shift<=.01))

def save(filename,text):
    file=Path("results")/filename
    if "--check" in sys.argv:
        if file.read_text()!=text: raise RuntimeError(f"Mismatch in {file}")
    else:
        file.write_text(text)

def table(name,rows):
    buf=io.StringIO()
    fields=list(dict.fromkeys(k for r in rows for k in r))
    writer=csv.DictWriter(buf,fieldnames=fields,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    save(name+".csv",buf.getvalue())

if __name__=="__main__":
    rows,balances=reconstruct()
    fits=[r for n in (32,16) for T in windows for R in radii for r in fit(rows,n,T,R)]
    sensitivity,asym=compare(rows)
    out=summary(rows,balances,fits,sensitivity,asym)
    table("measurements",list(rows.values()))
    table("energy",balances)
    table("fits",fits)
    table("sensitivity",sensitivity)
    table("asymmetry",asym)
    report=json.dumps(out,indent=2,allow_nan=False,default=lambda x:x.item())+"\n"
    save("summary.json",report)
    print(report,end="")
    if not out["valid"]: sys.exit("A numerical control failed")
