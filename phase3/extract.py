"""Measure the scattering matrix in flux units from independent real excitations."""
import subprocess,sys,io
import numpy as np
from pathlib import Path
from simulate import cases,levels,modes,ports,path,simpson

ticks=np.unique(np.r_[2000:5201:100,2640:2961:4,3920:4081])
omega=ticks/4000.
coarse=ticks%100==0
base=int(np.where(ticks==2800)[0][0])
orders=np.arange(-5,6)
inputs=[1,-1,2,3]

def calibrate():
    text=subprocess.check_output(["work/port"],input="\n".join(map(str,omega)),text=True)
    raw=np.loadtxt(io.StringIO(text)).reshape(len(omega),11,2,7)
    assert (raw[...,0]==orders[None,:,None]).all() and (raw[...,2]==[12,8]).all()
    assert (raw[...,1]==omega[:,None,None]).all()
    z=raw[...,3]+1j*raw[...,4]
    dz=raw[...,5]+1j*raw[...,6]
    assert np.max(abs((z.conj()*dz).imag/omega[:,None,None]-1))<1e-7
    return z,dz

def temporal(T):
    t=np.arange(T*20+1)*.05
    fade=np.clip((T-t)/48,0,1)
    weight=simpson(len(t),.05)*fade**3*(10-15*fade+6*fade**2)
    return np.exp(1j*omega[:,None]*t)*weight

def project(case,n,T):
    # Fourier signs: exp(+i omega t) and exp(-i m theta). No window in theta.
    mat=temporal(T)
    ft=np.empty((2,4,len(omega),2*n,len(modes(case))),dtype=complex)
    for i,k in enumerate(modes(case)):
        with np.load(path(case,n,k)) as fp:
            for j,x in enumerate(("U","J")):
                f=fp[x][:mat.shape[1]].reshape(mat.shape[1],-1)
                c=(mat.real.copy()@f+1j*(mat.imag.copy()@f)).reshape(len(omega),4,2*n)
                ft[j,:,:,:,i]=np.fft.fft(c,axis=2,norm="forward").transpose(1,0,2)
    assert np.isfinite(ft).all()
    return ft

def energy(case,n):
    rows=[]
    for k in modes(case):
        with np.load(path(case,n,k)) as fp:
            E,f=fp["E"],fp["flux"]
            fcheck=-2*np.pi*ports[:4]*np.mean(fp["U"]*fp["J"],axis=-1)
            assert np.allclose(fcheck,f[:,:4],rtol=1e-12,atol=1e-12)
            scale=np.maximum(-f[:,4],0)@simpson(len(f),.05)
            assert scale>0
            pair=.05/3*(f[:-1:2]+4*f[1::2]+f[2::2])
            accum=np.vstack([np.zeros(5),np.cumsum(pair,axis=0)[39::40]])
            for j,(a,b) in enumerate([(0,4),(1,3)]):
                left,right=accum[:,a],accum[:,b]
                res=(E[:,j]-E[0,j]+right-left)/scale
                rows.extend((k,j,i*4,E[i,j],left[i],right[i],scale,val) for i,val in enumerate(res))
    return np.asarray(rows)

def split(FT,cal,R):
    # J is the canonical radial momentum Q-vP. Angular products were taken on the grid.
    U,J=FT[:,3 if R==12 else 2]
    w=omega[:,None,None]
    H=1j*np.sqrt(R)*U/w
    dH=np.sqrt(R)*J+(1-1/R**2)*H/(2*R)
    h=np.ones(H.shape[:2],complex)
    d=1j*omega[:,None]*h
    index=0 if R==12 else 1
    h[:,orders]=cal[0][:,:,index]
    d[:,orders]=cal[1][:,:,index]
    h,d=h[:,:,None],d[:,:,None]
    wr=(h.conj()*d).imag
    assert wr.min()>0
    factor=np.sqrt(w*wr)/(2j*wr)
    return (H*d-dH*h)*factor,(h.conj()*dH-d.conj()*H)*factor

def scatter(case,FT,cal,R,truncate=False):
    A,B=split(FT,cal,R)
    m=np.asarray(modes(case))
    # A indexes measured incident modes in rows and real source patterns in columns.
    keep=np.where((abs(m)<5) if truncate else np.ones(len(m),bool))[0]
    active=m[keep]
    block=A[:,active][:,:,keep]
    target=inputs[:2] if case=="C" else inputs
    unit=(active[:,None]==target).astype(float)
    coeff=np.zeros((len(omega),len(m),len(target)),complex)
    coeff[:,keep]=np.linalg.solve(block,np.broadcast_to(unit,(len(omega),)+unit.shape))
    inc,out=A@coeff,B@coeff
    assert np.max(abs(inc[:,active]-unit))<1e-10
    fin=(abs(inc)**2).sum(axis=1)
    keep_in=np.ones(inc.shape[1],bool)
    keep_in[active]=False
    residual=(abs(inc[:,keep_in])**2).sum(axis=1)/fin
    eta=abs(out)**2/fin[:,None,:]
    G=eta.sum(axis=1)-1
    def flux(j):
        U,J=FT[:,j]
        return -ports[j]*((U@coeff).conj()*(J@coeff)).real.sum(axis=1)/fin
    direct=flux(3 if R==12 else 2)
    err=np.max(abs(G-direct))
    assert err<=1e-9,err
    return dict(G=G,residual=residual,eta=eta[:,orders],F0=flux(0),F1=flux(1),
                cond=np.linalg.cond(block),closure=err,tail=eta[:,6:-5].sum(axis=1))

def measure(case,n,cal):
    result={"energy":energy(case,n)}
    ft=project(case,n,192)
    for name,R in [("main",12),("near",8),("less",12)]:
        stats=scatter(case,ft,cal,R,name=="less")
        result.update({name+"_"+k:v for k,v in stats.items()})
    del ft
    stats=scatter(case,project(case,n,160),cal,12)
    result.update({"short_"+k:v for k,v in stats.items()})
    assert all(np.isfinite(v).all() for v in result.values())
    return result

def reduced(case,n): return Path(f"work/analysis/{case}_{n}.npz")

if __name__=="__main__":
    Path("work/analysis").mkdir(exist_ok=True)
    cal=calibrate()
    for n in levels:
        for case in cases:
            if "--ready" in sys.argv and (reduced(case,n).exists() or
                not all(path(case,n,k).is_file() for k in modes(case))): continue
            r=measure(case,n,cal)
            np.savez(reduced(case,n),**r)
            G=r["main_G"][:,0]
            print(case,n,"peak",omega[G.argmax()],G.max(),"at 1",G[ticks==4000],
                  "E",abs(r["energy"][:,-1]).max(),"X",r["main_eta"][base,[4,7,8],0],
                  "F",abs(G-r["main_F1"][:,0]).max(),flush=True)
