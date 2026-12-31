"""Flux-normalized scattering for the two incident channels, with the circular basis for each circulation."""
import numpy as np
from simulate import spins, modes, omega, path, radii, simpson, windows, resolution, ports

orders=np.arange(-5,6)
base=np.loadtxt("results/basis.txt").reshape(len(spins),len(omega),11,len(radii),8)[:,:,:,::-1]
assert (base[...,0]==np.array(spins)[:,None,None,None]).all()
assert (base[...,1]==orders[None,None,:,None]).all() and (base[...,3]==radii).all()
assert (base[...,2]==omega[None,:,None,None]).all()
z=base[...,4]+1j*base[...,5]
dz=base[...,6]+1j*base[...,7]
assert np.max(abs((z.conj()*dz).imag/omega[None,:,None,None]-1))<1e-7

def energy(E,f):
    scale=np.maximum(-f[:,-1],0)@simpson(len(f),.05)
    assert scale>0
    integral=np.cumsum(.05/3*(f[:-1:2]+4*f[1::2]+f[2::2]),axis=0)[39::40]
    res=(E[1:]-E[0]+integral[:,-1]-integral[:,0])/scale
    peak=int(abs(res).argmax())
    return dict(t_peak=4*(peak+1),max_abs=abs(res[peak]),final=res[-1],incoming=scale)

def measure(ft,spin,iw,i):
    m=modes
    R,w=radii[i],omega[iw]
    U,J=ft[:,i+2]
    H=1j*np.sqrt(R)*U/w
    dH=np.sqrt(R)*J+(1-1/R**2)*H/(2*R)
    h=np.ones((len(H),1),complex)
    d=1j*w*h
    h[orders,0],d[orders,0]=z[spins.index(spin),iw,:,i],dz[spins.index(spin),iw,:,i]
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
              spectral=max(abs(direct-flux(1,.8))))
    data["K"]=data["B"]/data["A"]
    assert np.isfinite(list(data.values())).all()
    return data

def extract(level,n,spin,balances):
    rings=len(ports)
    signals=[]
    for k in modes:
        with np.load(path(level,n,spin,k)) as fp:
            U,J,E,f=[fp[name] for name in ("U","J","E","flux")]
        assert U.shape==J.shape==(2,len(omega),rings,resolution(n)[1])
        assert E.shape==(193,) and f.shape==(15361,rings)
        assert all(np.isfinite(x).all() for x in (U,J,E,f))
        signals.append(np.fft.fft([U,J],axis=-1,norm="forward"))
        balances.append(dict(n=n,C=spin,k=k,**energy(E,f)))
    ft=np.stack(signals,axis=-1)
    for it,T in enumerate(windows):
        for iw,w in enumerate(omega):
            for i,R in enumerate(radii):
                yield dict(n=n,C=spin,T=T,w=w,R=R,
                           **measure(ft[:,it,iw],spin,iw,i))
