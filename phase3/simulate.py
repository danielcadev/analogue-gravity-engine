"""Run independent real sources on HIP, save boundary fields and energy integrals."""
from pathlib import Path
import sys, time, subprocess
import numpy as np

cases={"C":(0.,0.),"Q5":(.05,0.),"Q10":(.10,0.),"M":(.05,.035)}
levels=[16,32,64]
ports=np.array([.625,.75,8.,12.,12.625])
def modes(case):
    return {"C":[-1,1],"Q5":[-5,-3,-2,-1,1,2,3,5],
            "Q10":[-5,-3,-2,-1,1,2,3,5],"M":list(range(-5,6))}[case]

def background(r,theta,e,d):
    x=1/r
    c2,s2=e*np.cos(2*theta),e*np.sin(2*theta)
    c3,s3=d*np.cos(3*theta),d*np.sin(3*theta)
    v=-x-x**3*c2-x**4*c3
    om=x*x-x**4*s2-x**5*s3
    vr=x*x+3*x**4*c2+4*x**5*c3
    omr=-2*x**3+4*x**5*s2+5*x**6*s3
    va=2*x**3*s2+3*x**4*s3
    oma=-2*x**4*c2-3*x**5*c3
    return np.array([v,om,vr,omr,va,oma,np.broadcast_to(x,v.shape)])

def simpson(n,h):
    assert n%2==1
    w=np.full(n,2.)
    w[1::2]=4
    w[[0,-1]]=1.
    return w*(h/3)

def path(case,n,k):
    return Path(f"work/data/{case}_{n}_{k}.npz")

def reduce(n,field,target):
    idx=np.rint((ports-.625)*n).astype(int)
    raw=np.memmap("work/state.bin",dtype="<f8",mode="r")
    count=3841*5*3*2*n
    trace=raw[:count].reshape(3841,5,3,2*n)
    cuts=raw[count:].reshape(49,12*n+1,3,2*n)
    assert np.array_equal(cuts[:,idx],trace[::80])
    v,om=field[:2,idx]
    p,q,l=trace.transpose(2,0,1,3)
    P,Q=.5*(p+q),.5*(q-p)
    U=P-v*Q-om*l
    J=Q-v*P
    flux=-2*np.pi*ports*np.mean(J*U,axis=-1)
    v,om=field[:2]
    r=.625+np.arange(12*n+1)[:,None]/n
    energy=[]
    for snap in cuts:
        p,q,l=snap.transpose(1,0,2)
        P,Q=.5*(p+q),.5*(q-p)
        dens=2*np.pi*np.mean(r*(P*(P-v*Q-om*l)-.5*(P*P-Q*Q-(l/r)**2)),axis=-1)
        energy.append([dens[a:b+1]@simpson(b-a+1,1/n) for a,b in ((0,12*n),(idx[1],idx[3]))])
    tmp=target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f,U=U[:,:4],J=J[:,:4],flux=flux,E=energy)
    tmp.replace(target)

def run(case,n,k):
    theta=np.arange(2*n)*np.pi/n
    r=.625+np.arange(12*n+1)[:,None]/n
    field=background(r,theta,*cases[case])
    assert np.max(field[0,:n//8+1])< -1 and np.max(field[0])<0
    # +/- labels index the real cosine/sine stimuli, not physical incident modes.
    shape=np.cos(k*theta) if k>=0 else np.sin(-k*theta)
    z=(np.arange(2*960*n+1)/(10*n)-18.)/2.
    pulse=(z**4-6*z*z+3)*np.exp(-.5*z*z)
    with open("work/load.bin","wb") as f:
        for a in (shape,pulse,field): a.astype("<f8",copy=False).tofile(f)
    t=time.monotonic()
    subprocess.run(["python3","-B","../rocm.py","work/flow",str(n)],check=True)
    reduce(n,field,path(case,n,k))
    print(f"{case} n={n} source={k} complete {time.monotonic()-t:.2f} s",flush=True)

if __name__=="__main__":

    Path("work/data").mkdir(parents=True,exist_ok=True)
    for n in levels:
        for case in cases:
            for k in modes(case):
                if "--resume" in sys.argv and path(case,n,k).is_file(): continue
                run(case,n,k)
