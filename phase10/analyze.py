"""Phase 10. Compare the fixed cubic prediction to the full 2D data."""
from pathlib import Path
import csv, io, sys
import numpy as np
from simulate import h, spins, omega, radii, levels, jobs, resolution
from extract import extract

def table(filename):
    with open(filename) as f:
        return list(csv.DictReader(f))

def slope(D):
    assert spins == [h,-h,2*h,-2*h]
    d1=(D[0]-D[1])/(2*h)
    d2=(D[2]-D[3])/(4*h)
    return (4*d1-d2)/3,d1

# No degree of freedom is inferred from the GPU.
def theory(e,detector):
    def predict(dr,r):
        data=np.loadtxt("../phase9/results/amplitudes.csv",delimiter=",",skiprows=1)
        data=data[(data[:,2]==dr)&(data[:,3]==r)]
        z=[]
        for c in spins:
            t=data[data[:,1]==c]
            assert np.array_equal(t[:,0],omega)
            z.append(t[:,4:12:2]+1j*t[:,5:12:2])
        u,v,x,y=np.moveaxis(z,-1,0)
        a,b=abs(u)**2,abs(x)**2
        p,q=2*(u.conj()*v).real,2*(x.conj()*y).real
        d0=(b-a)/(b+a)
        return slope(d0+e*e*((q-p)-d0*(p+q))/(a+b))[0]
    r=384 if detector=='inf' else 64
    s=predict(.01,r)
    u=abs(s-predict(.005,r))
    if detector=='inf': u=np.maximum(u,abs(s-predict(.01,192)))
    return s,u

def fit(y,short=False):
    # Input dimensions C, window, omega, R, channel.
    keep=radii>=(32 if short else 24)
    x=32/radii[keep]
    X=np.column_stack([np.ones_like(x),x*x] if short else [np.ones_like(x),x*x,x**3])
    z=np.moveaxis(y[...,keep,:],-2,0)
    return np.linalg.lstsq(X,z.reshape(len(x),-1),rcond=None)[0][0].reshape(z.shape[1:])

def grid(level,n):
    energy=[]
    data=[r for c in spins for r in extract(level,n,c,energy)]
    assert len(data)==4*2*33*11 and len(energy)==16
    y=np.array([[t['A'],t['B']] for t in data]).reshape(4,2,len(omega),len(radii),2)
    assert all(np.isfinite(list(r.values())).all() for r in data+energy)
    lim,alt=fit(y),fit(y,True)
    combined=np.concatenate([y,lim[...,None,:],alt[...,None,:]],axis=-2)
    assert (combined>0).all()
    a,b=combined[::2],combined[1::2,...,::-1]
    checks={k:max(t[k] for t in data) for k in ('cond','closure','leakage','spectral')}
    checks.update(energy=max(r['max_abs'] for r in energy),swap=np.max(abs(a/b-1)))
    q=checks
    ok=q['cond']<1e5 and q['closure']<=1e-9 and q['swap']<=1e-8
    if n!=16: ok=ok and q['leakage']<=1e-4 and q['spectral']<=5e-4 and q['energy']<=.001
    nr,na=resolution(n)
    controls=dict(n=n,nr=nr,angles=na,**q,valid=bool(ok))
    return {'inf':lim,'64':y[...,-1,:],'alt':alt},data,energy,controls

def errors(e,g,R):
    pred,ub=theory(e,R)
    variants={'primary':g[32][R][:,0], 'coarse':g[16][R][:,0], 'short':g[32][R][:,1]}
    if R=='inf': variants['fit']=g[32]['alt'][:,0]
    if 64 in g: variants['fine']=g[64][R][:,0]
    ref=variants['primary']
    def estimate(y):
        a,b=y[...,0],y[...,1]
        return slope((b-a)/(b+a))
    s,d1=estimate(ref)
    variations={name:abs(estimate(t)[0]-s) for name,t in variants.items() if name!='primary'}
    variations['spin']=abs(d1-s)
    u=np.max(list(variations.values()),axis=0)
    ab=np.max([abs(t/ref-1) for t in variants.values()],axis=(0,1,3))
    E=abs(pred/s-1)
    margin=E+3*(u+ub)/abs(s)
    if e==.1:
        old=np.array([float(r['s']) for r in table('../phase7/results/scaling.csv') if r['R']==R])
        P=np.array([float(r['s_cubic' if R=='inf' else 's_R64']) for r in table('../phase9/results/slopes.csv')])
        ref_GPU,ref_Born=abs(s/old-1),abs(pred/P-1)
    rows=[]
    for j,w in enumerate(omega):
        ok=ab[j]<=.01 and u[j]<=.01*abs(s[j]) and ub[j]<=.001*abs(pred[j])
        if e==.1: ok=ok and ref_GPU[j]<=.001 and ref_Born[j]<=1e-8
        row=dict(epsilon=e,R=R,w=w,s_GPU=s[j],s_cubic=pred[j],error=E[j],within=bool(E[j]<=.02),
                 u_GPU=u[j],u_Born=ub[j],error_margin=margin[j],u_AB_relative=ab[j],valid=bool(ok))
        for k in ('coarse','short','fit','fine','spin'):
            row['u_'+k]=variations[k][j] if k in variations else None
        row.update(phase7=ref_GPU[j] if e==.1 else None,phase9=ref_Born[j] if e==.1 else None)
        rows.append(row)
    return rows

def summarize(e,rows,valid):
    worst=max(rows,key=lambda t:t['error'])
    largest=max(rows,key=lambda t:t['error_margin'])
    good=bool(valid and all(r['valid'] for r in rows))
    return dict(epsilon=e,R=worst['R'],within=sum(r['within'] for r in rows),
        max_error=worst['error'],worst_w=worst['w'],mean_error=np.mean([t['error'] for t in rows]),
        margin_within=sum(t['error_margin']<=.02 for t in rows),max_margin=largest['error_margin'],
        margin_w=largest['w'],max_u_rel=max(t['u_GPU']/abs(t['s_GPU']) for t in rows),
        max_ab_rel=max(t['u_AB_relative'] for t in rows),v_out_max=-.5+27*e/8,
        controls=good,passed=bool(good and worst['error']<=.02))

def save(name,body,check):
    f=Path('results')/name
    if check:
        if f.read_text()!=body: raise ValueError(f'Mismatch in {name}')
    else:
        f.write_text(body)

def analyze(selected,check=False,preview=False):
    tables={k:[] for k in ('measurements','energy','controls','slopes','summary')}
    for level in sorted(selected):
        e=level/10000
        g={}
        valid=True
        for n in sorted({task[1] for task in jobs(level)}):
            g[n],raw,energy,q=grid(level,n)
            valid &= q['valid']
            tables['controls'].append(dict(epsilon=e,**q))
            for key,rows in [('measurements',raw),('energy',energy)]:
                tables[key].extend(dict(epsilon=e,**r) for r in rows)
        parts=[errors(e,g,R) for R in ['inf','64']]
        valid &= all(t['valid'] for rows in parts for t in rows)
        for rows in parts:
            assert len(rows)==33 and all(np.isfinite(x) for r in rows for x in r.values() if x is not None and not isinstance(x,str))
            r=summarize(e,rows,valid)
            tables['slopes'].extend(rows)
            tables['summary'].append(r)
            print(f"{e:.4f} R={r['R']:>3}  {r['within']}/33  max={100*r['max_error']:.6f}% at {r['worst_w']:.3f}  margin={100*r['max_margin']:.6f}%  controls={r['controls']}",flush=True)
    if preview: return tables
    for name,rows in tables.items():
        f=io.StringIO()
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        save(name+'.csv',f.getvalue(),check)
    return tables

if __name__=='__main__':
    preview=[int(v) for v in sys.argv[1:] if v.isdecimal()]
    all_levels=sorted({int(p.name.split('_')[0][1:]) for p in Path('work/data').glob('e*_n*.npz')})
    if not preview: assert set(levels)<=set(all_levels)
    analyze(preview or all_levels,'--check' in sys.argv,bool(preview))
