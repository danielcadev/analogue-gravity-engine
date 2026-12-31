"""Phase 5. Advance real fields on HIP and retain both Fourier windows, E and flux."""
from pathlib import Path
import sys, time, subprocess
import numpy as np

windows=(768,688)
omega=np.arange(20,53)/40

def radii(span): return np.arange(24,span,4)

def modes(j,extended=False):
    if j==0: return [-1,1]
    if extended: return [-5,-3,-1,1,3,5]
    return [-3,-1,1,3]

def jobs(outer=False):
    if outer:
        for k in modes(8): yield 32,84,8,k
        return
    for n in (16,32):
        for k in modes(8): yield n,68,8,k
    for k in modes(0): yield 32,68,0,k
    for k in [-5,5]: yield 32,68,8,k

def path(n,span,j,k):
    return Path(f"work/data/n{n}_L{span}_e{j}_k{k}.npz")

def background(r,theta,e):
    x=1/r
    c,s=e*np.cos(2*theta),e*np.sin(2*theta)
    v=-x-x**3*c
    om=x*x-x**4*s
    vr=x*x+3*x**4*c
    omr=-2*x**3+4*x**5*s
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

def reduce(n,span,field,target):
    ports=np.r_[.625,.75,radii(span),span+.625]
    idx=np.rint((ports-.625)*n).astype(int)
    raw=np.memmap("work/state.bin",dtype="<f8",mode="r")
    count=15361*len(ports)*3*2*n
    trace=raw[:count].reshape(15361,len(ports),3,2*n)
    cuts=raw[count:].reshape(193,span*n+1,3,2*n)
    assert np.array_equal(cuts[:,idx],trace[::80])
    v,om=field[:2,idx]
    p,q,l=trace.transpose(2,0,1,3)
    P,Q=.5*(p+q),.5*(q-p)
    U=P-v*Q-om*l
    J=Q-v*P
    flux=-2*np.pi*ports*np.mean(J*U,axis=-1)
    v,om=field[:2]
    r=.625+np.arange(span*n+1)[:,None]/n
    energy=[]
    for snap in cuts:
        p,q,l=snap.transpose(1,0,2)
        P,Q=.5*(p+q),.5*(q-p)
        dens=2*np.pi*np.mean(r*(P*(P-v*Q-om*l)-.5*(P*P-Q*Q-(l/r)**2)),axis=-1)
        energy.append(dens@simpson(span*n+1,1/n))
    tmp=target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f,U=temporal(U),J=temporal(J),flux=flux,E=energy)
    tmp.replace(target)

def run(n,span,j,k):
    theta=np.arange(2*n)*np.pi/n
    r=.625+np.arange(span*n+1)[:,None]/n
    field=background(r,theta,j/80)
    assert np.max(field[0,:n//8+1])< -1 and np.max(field[0])<0
    # +/- labels index the real cosine/sine stimuli, not physical incident modes.
    shape=np.cos(k*theta) if k>=0 else np.sin(-k*theta)
    z=(np.arange(2*3840*n+1)/(10*n)-18.)/2.
    pulse=(z**4-6*z*z+3)*np.exp(-.5*z*z)
    with open("work/load.bin","wb") as f:
        for a in (shape,pulse,field): a.astype("<f8",copy=False).tofile(f)
    t=time.monotonic()
    subprocess.run(["python3","-B","../rocm.py","work/flow",str(n),str(span)],check=True)
    reduce(n,span,field,path(n,span,j,k))
    print(f"n={n} L={span} epsilon={j/80} k={k} complete {time.monotonic()-t:.2f} s",flush=True)

if __name__=="__main__":

    outer="--outer" in sys.argv
    if outer: subprocess.run(["sha256sum","-c","forecast.sha256"],check=True)
    for job in jobs(outer):
        if "--resume" in sys.argv and path(*job).is_file(): continue
        run(*job)
