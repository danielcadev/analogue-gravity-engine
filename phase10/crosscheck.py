"""Independent reconstruction of the slopes from the tabulated fluxes and phase 9."""
from collections import defaultdict
import numpy as np
import csv
def table(path):
    with open(path) as f: return list(csv.DictReader(f))

data=defaultdict(list)
for row in table("results/measurements.csv"):
    if row['n']=='32' and row['T']=='768':
        key=(row['epsilon'],row['w'],float(row['C']))
        data[key].append([float(row[k]) for k in ('R','A','B')])
controls={r['w']:r for r in table('../phase9/results/slopes.csv')}
c=np.array([-.0125,-.00625,.00625,.0125])
design=np.column_stack((c,c**3))
gpu,born=[],[]
for row in table("results/slopes.csv"):
    e,w,R=row['epsilon'],row['w'],row['R']
    y=np.array([data[e,w,v] for v in c])
    assert y.shape==(4,11,3) and np.all(y[:,:,0]==np.arange(24,65,4))
    if R=='inf':
        x=32/y[0,:,0]
        weights=np.linalg.pinv(np.column_stack((1+0*x,x**2,x**3)))[0]
        a,b=np.einsum('j,ijk->ki',weights,y[:,:,1:])
        # The cubic correction to the slope is affine in epsilon squared.
        old=controls[w]
        s0=float(old['s_linear'])
        s=s0+(float(e)/.1)**2*(float(old['s_cubic'])-s0)
        born.append(abs(s/float(row['s_cubic'])-1))
    else:
        assert R=="64"
        a,b=y[:,-1,1:].T
    d=(b-a)/(b+a)
    slope=np.linalg.lstsq(design,d,rcond=None)[0][0]
    gpu.append(abs(slope/float(row['s_GPU'])-1))
    error=abs(float(row['s_cubic'])/slope-1)
    assert abs(error-float(row['error']))<1e-9
    assert (error<=.02)==(row['within']=='True')
assert len(gpu)==2*len(born) and max(gpu)<1e-9 and max(born)<1e-10
print(f'Algebraic check of {len(gpu)} GPU slopes and {len(born)} cubic slopes. Relative maxima {max(gpu):.3g} and {max(born):.3g}.')
