"""Phase 10. Advance real fields on HIP and retain both Fourier windows, E and flux."""
from pathlib import Path
import sys, time, subprocess
import numpy as np

windows=(768,688)
omega=np.arange(20,53)/40

span=68
radii=np.arange(24,span,4)
modes=[-3,-1,1,3]
h=1/160
spins=[h,-h,2*h,-2*h]
levels=[1000,1481,500,1200,1400,1450,1480]  # integer units of 0.0001
inner=2/3
ports=np.r_[inner,.8,radii,span+inner]

def resolution(n):
    assert n in (16,32,64)
    return 15*n//16,min(2*n,64)

def jobs(level):
    assert 0<level<=1481
    for n in ([16,32,64] if level==1481 else [16,32]):
        for spin in spins:
            for k in modes: yield level,n,spin,k

def path(level,n,spin,k):
    return Path(f"work/data/e{level}_n{n}_C{spin}_k{k}.npz")

def background(r,theta,spin,e):
    x=1/r
    c,s=e*np.cos(2*theta),e*np.sin(2*theta)
    v=-x-x**3*c
    om=spin*x*x-x**4*s
    vr=x*x+3*x**4*c
    omr=-2*spin*x**3+4*x**5*s
    va=2*x**3*s
    oma=-2*x**4*c
    return np.array([v,om,vr,omr,va,oma,np.broadcast_to(x,v.shape)])

def simpson(n,h):
    assert n%2==1
    w=np.full(n,2.)
    w[1::2]=4
    w[[0,-1]]=1.
    return w*(h/3)

def temporal(X):
    f=X.reshape(len(X),-1)
    out=[]
    for T in windows:
        t=np.arange(20*T+1)*.05
        fade=np.clip((T-t)/64,0,1)
        wt=simpson(len(t),.05)*fade**3*(10-15*fade+6*fade**2)*np.exp(1j*omega[:,None]*t)
        out.append(wt.real.copy()@f[:len(t)] + 1j*(wt.imag.copy()@f[:len(t)]))
    return np.asarray(out).reshape(len(windows),len(omega),*X.shape[1:])

def reduce(n,field,target):
    nr,na=resolution(n)
    idx=np.rint((ports-inner)*nr).astype(int)
    assert np.max(abs(inner+idx/nr-ports))<1e-12
    raw=np.memmap("work/state.bin",dtype="<f8",mode="r")
    count=15361*len(ports)*3*na
    trace=raw[:count].reshape(15361,len(ports),3,na)
    cuts=raw[count:].reshape(193,span*nr+1,3,na)
    assert np.array_equal(cuts[:,idx],trace[::80])
    v,om=field[:2,idx]
    p,q,l=trace.transpose(2,0,1,3)
    P,Q=.5*(p+q),.5*(q-p)
    U=P-v*Q-om*l
    J=Q-v*P
    flux=-2*np.pi*ports*np.mean(J*U,axis=-1)
    v,om=field[:2]
    r=inner+np.arange(span*nr+1)[:,None]/nr
    energy=[]
    for snap in cuts:
        p,q,l=snap.transpose(1,0,2)
        P,Q=.5*(p+q),.5*(q-p)
        dens=2*np.pi*np.mean(r*(P*(P-v*Q-om*l)-.5*(P*P-Q*Q-(l/r)**2)),axis=-1)
        energy.append(dens@simpson(span*nr+1,1/nr))
    tmp=target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f,U=temporal(U),J=temporal(J),flux=flux,E=energy)
    tmp.replace(target)

def run(level,n,spin,k):
    nr,na=resolution(n)
    theta=np.arange(na)*(2*np.pi/na)
    r=inner+np.arange(span*nr+1)[:,None]/nr
    field=background(r,theta,spin,level/10000)
    vmax=1+np.max(field[0,0])
    assert vmax<0 and np.max(field[0])<0
    assert abs(vmax-(-.5+27*level/80000))<1e-14
    # +/- labels index the real cosine/sine stimuli, not physical incident modes.
    shape=np.cos(k*theta) if k>=0 else np.sin(-k*theta)
    z=(np.arange(2*3840*n+1)/(10*n)-18.)/2.
    pulse=(z**4-6*z*z+3)*np.exp(-.5*z*z)
    with open("work/load.bin","wb") as f:
        for a in (shape,pulse,field): a.astype("<f8",copy=False).tofile(f)
    t=time.monotonic()
    subprocess.run(["python3","-B","../rocm.py","work/flow",str(n),str(span)],check=True)
    reduce(n,field,path(level,n,spin,k))
    print(f"e={level} n={n} C={spin} k={k} complete {time.monotonic()-t:.2f} s",flush=True)

if __name__=="__main__":
    for level in (list(map(int,sys.argv[1:])) or levels):
        for job in jobs(level):
            if not path(*job).exists():
                run(*job)
