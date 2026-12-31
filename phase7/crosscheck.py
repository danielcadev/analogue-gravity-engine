# Cross-check at R=64 using the angular Fourier sum and a local 2-by-2 solve.
import numpy as np
import csv
spins=sorted([-1,0,1,-.00625,.00625,-.0125,.0125,-.025,.025,.05]+[i/10 for i in range(1,10)])
r=64
w=np.arange(20,53)/40
data=np.loadtxt("results/basis.txt")
basis=data[data[:,3]==r].reshape(len(spins),33,11,8)
assert np.all(basis[...,0]==np.array(spins)[:,None,None])
def manual(c,n=32):
    N=2*n
    modes=[-3,-1,1,3]
    m=np.arange(N)
    m[m>=N//2]-=N
    proj=np.exp(-2j*np.pi*np.outer(m,np.arange(N))/N)/N
    det=[]
    for k in modes:
        with np.load(f"work/data/n{n}_C{c}_k{k}.npz") as f:
            det.append(np.stack([f[key][0,:,-2,:] for key in ['U','J']]))
    ft=np.einsum('mj,kfwj->wmfk',proj,np.array(det),optimize=True)
    t=basis[spins.index(c)]
    H=np.ones((33,N),complex); Hp=1j*w[:,None]*H
    H[:,np.arange(-5,6)]=t[:,:,4]+1j*t[:,:,5]
    Hp[:,np.arange(-5,6)]=t[:,:,6]+1j*t[:,:,7]
    scale=np.sqrt(r*w[:,None]*np.imag(H.conj()*Hp))
    M=np.empty((33,N,2,2),complex)
    M[:,:,0,0]=-1j*w[:,None]*H.conj()/scale
    M[:,:,0,1]=-1j*w[:,None]*H/scale
    M[:,:,1,1]=(Hp-.5/r*(1-r**-2)*H)/scale
    M[:,:,1,0]=M[:,:,1,1].conj()
    amplitudes=np.linalg.solve(M,ft)
    inc,out=amplitudes[:,:,0],amplitudes[:,:,1]
    inverse=np.linalg.pinv(inc[:,modes,:])[:,:,[2,1]]
    pin=np.linalg.norm(inc@inverse,axis=1)**2
    pout=np.abs(out@inverse)**2
    a,b=pout[:,-1,0]/pin[:,0],pout[:,1,1]/pin[:,1]
    return np.stack([a,b],axis=1)

obs=list(csv.DictReader(open("results/transfers.csv")))
direct={c:manual(c) for c in spins}
errors=[]
for c in spins:
    table=[row for row in obs if row["R"]=="64" and float(row["C"])==c]
    assert np.array_equal(np.array([float(row['w']) for row in table]),w)
    ref=np.array([[float(row['A']),float(row['B'])] for row in table])
    errors.extend(np.abs(direct[c]/ref-1).flat)
print(f"{len(errors)} transfers at R = 64. Maximum relative difference {max(errors):.4e}")
contrast={c:(b-a)/(b+a) for c,(a,b) in ((c,pair.T) for c,pair in direct.items())}
t=np.array([-.0125,-.00625,.00625,.0125])
beta=np.linalg.lstsq(np.array([t,t**3]).T,np.array([contrast[c] for c in t]),rcond=None)[0]
target=[float(row["s"]) for row in csv.DictReader(open("results/scaling.csv")) if row["R"]=="64"]
print(f"33 contrast slopes. Maximum relative difference {max(abs(beta[0]/target-1)):.4e}")
assert max(errors)<1e-11 and max(abs(beta[0]/target-1))<1e-10
