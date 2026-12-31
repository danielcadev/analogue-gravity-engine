"""Flux-normalized scattering for the two incident channels, as in phase 4."""
import numpy as np
from simulate import modes, omega, path, radii, simpson, windows

orders=np.arange(-5,6)
Rall=radii(84)
base=np.loadtxt("results/basis.txt").reshape(len(omega),11,len(Rall),7)[:,:,::-1]
assert (base[...,0]==orders[None,:,None]).all() and (base[...,2]==Rall).all()
assert (base[...,1]==omega[:,None,None]).all()
z=base[...,3]+1j*base[...,4]
dz=base[...,5]+1j*base[...,6]
assert np.max(abs((z.conj()*dz).imag/omega[:,None,None]-1))<1e-7

def energy(E,f):
    scale=np.maximum(-f[:,-1],0)@simpson(len(f),.05)
    assert scale>0
    integral=np.cumsum(.05/3*(f[:-1:2]+4*f[1::2]+f[2::2]),axis=0)[39::40]
    res=(E[1:]-E[0]+integral[:,-1]-integral[:,0])/scale
    peak=int(abs(res).argmax())
    return dict(t_peak=4*(peak+1),max_abs=abs(res[peak]),final=res[-1],incoming=scale)

def measure(ft,m,iw,i):
    R,w=Rall[i],omega[iw]
    U,J=ft[:,i+2]
    H=1j*np.sqrt(R)*U/w
    dH=np.sqrt(R)*J+(1-1/R**2)*H/(2*R)
    h=np.ones((len(H),1),complex)
    d=1j*w*h
    h[orders,0],d[orders,0]=z[iw,:,i],dz[iw,:,i]
    wr=(h.conj()*d).imag
    factor=np.sqrt(w*wr)/(2j*wr)
    incoming=(H*d-dH*h)*factor
    outgoing=(h.conj()*dH-d.conj()*H)*factor
    unit=(np.array(m)[:,None]==[1,-1]).astype(float)
    c=np.linalg.solve(incoming[m],unit)
    inc,out=incoming@c,outgoing@c
    assert np.max(abs(inc[m]-unit))<1e-10
    fin=(abs(inc)**2).sum(axis=0)
    eta=abs(out)**2/fin
    G=eta.sum(axis=0)-1
    def flux(j,r):
        U,J=ft[:,j]
        return -r*((U@c).conj()*(J@c)).real.sum(axis=0)/fin
    direct=flux(i+2,R)
    outside=np.ones(len(H),bool)
    outside[m]=False
    data=dict(A=eta[-1,0],B=eta[1,1],G1=G[0],Gm1=G[1],
              cond=np.linalg.cond(incoming[m]),closure=max(abs(G-direct)),
              leakage=max((abs(inc[outside])**2).sum(axis=0)/fin),
              spectral=max(abs(direct-flux(1,.75))))
    if 3 in m:
        data["K"]=data["B"]/data["A"]
    else:
        data["cross"]=max(np.delete(eta[:,j],k).sum() for j,k in enumerate([1,-1]))
    assert np.isfinite(list(data.values())).all()
    return data

def extract(n,L,j,extended,balances):
    m=modes(j,extended)
    rings=len(radii(L))+3
    signals=[]
    for k in m:
        with np.load(path(n,L,j,k)) as fp:
            U,J,E,f=[fp[name] for name in ("U","J","E","flux")]
        assert U.shape==J.shape==(2,len(omega),rings,2*n)
        assert E.shape==(193,) and f.shape==(15361,rings)
        assert all(np.isfinite(x).all() for x in (U,J,E,f))
        signals.append(np.fft.fft([U,J],axis=-1,norm="forward"))
        balances[n,L,j,k]=dict(n=n,span=L,epsilon=j/80,k=k,**energy(E,f))
    ft=np.stack(signals,axis=-1)
    for it,T in enumerate(windows):
        for iw,w in enumerate(omega):
            for i,R in enumerate(radii(L)):
                yield dict(n=n,span=L,epsilon=j/80,m_max=max(m),T=T,w=w,R=R,
                           **measure(ft[:,it,iw],m,iw,i))
