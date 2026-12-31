"""Check the small public archive and reconstruct its primary numerical claims."""
from pathlib import Path
from hashlib import sha256
import csv,json,os,sys,subprocess
import numpy as np

if not __debug__: raise SystemExit("Run without -O to enable validation.")
os.chdir(Path(__file__).resolve().parent)
def phase(i):
    return Path('phase1-2' if i<3 else f'phase{i}')
def data(i,name):
    with (phase(i)/'results'/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def summary(i):
    return json.loads((phase(i)/'results/summary.json').read_text())
def col(rows,key):
    return np.array([float(r[key]) for r in rows])
def same(x,y,tol=1e-10):
    np.testing.assert_allclose(x,y,rtol=tol,atol=1e-13)

files=Path('SHA256SUMS').read_text().splitlines()
for line in files:
    digest,name=line.split('  ',1)
    p=Path(name)
    assert p.is_file() and p.stat().st_size<=20_000_000, name
    assert sha256(p.read_bytes()).hexdigest()==digest,name
print(f'SHA-256 verified for {len(files)} files.')

# The released time series and the archived full-field fingerprints are separate checks.
d=summary(1)
assert all(d['tests'].values()) and len(d['tests'])==120
assert sum(t['doubles'] for t in d['comparison'].values())==32303040
raw={f:h for h,f in (s.split() for s in (phase(1)/'recorded.sha256').read_text().splitlines())}
for k,t in d['comparison'].items():
    assert t['exact'] and t['unequal_words']==0
    assert raw[f'work/cpu_{k}.bin']==raw[f'work/gpu_{k}.bin']
for p in (phase(1)/'results').glob('cpu_*.csv'):
    assert p.read_bytes()==p.with_name('gpu_'+p.name[4:]).read_bytes()
sig=data(1,'cpu_causal')
assert max(abs(col(sig,'in_r15')))/max(abs(col(sig,'out_r15')))<1e-5
rms=[]
for n in (20,40,80):
    obs=[r for r in data(1,f'cpu_{n}_spectrum') if float(r['r'])==6]
    assert len(obs)==94
    same(col(obs,'G'),col(obs,'Fout')/col(obs,'Fin')-1)
    rms.append(np.mean((col(obs,'G')-col(obs,'G_ODE'))**2)**.5)
    assert max(abs(col(data(1,f'cpu_{n}_energy'),'residual')))<.001
assert min(np.log2(np.array(rms[:-1])/rms[1:]))>=2.5
assert max(abs(col(obs,'G_minus_ODE')))<6.54e-8
for m,w,g in [(1,.7,.2123814633492782),(2,1.675,.04731478624833652)]:
    sub=[t for t in obs if int(t['m'])==m]
    peak=max(sub,key=lambda t:float(t['G']))
    same([float(peak['w']),float(peak['G'])],[w,g])
    assert all(float(t['G'])<0 for t in sub if float(t['w'])>m)
    print(f'Circular m={m}, peak {100*g:.6f}% at omega={w}')
assert all(float(r['G'])<0 for r in obs if int(r['m'])==-1)
assert all(summary(3)['checks'].values())
peaks=data(3,'peaks')
assert len(peaks)==4 and all(int(t['above_detected'])==0 for t in peaks)
assert float(next(t for t in peaks if t['case']=='Q10')['change'])<0

# Fit the four energy fractions, then extrapolate A and B individually.
q=[t for t in data(4,'measurements') if (t['n'],t['span'],t['T'],t['R'],t['m_max'])==('32','34','320','32','3')]
e=col(q,'epsilon')
assert len(e)==6 and summary(4)['valid']
for k in ('1_to_-1','-1_to_1','1_to_3','3_to_1'):
    y=col(q,k)
    p=np.polyfit(np.log(e),np.log(y),1)[0]
    assert abs(p-2)<=.01 and np.ptp(y/e**2)/min(y/e**2)<=.01
    print(f'Channel {k}, energy exponent {p:.6f}')
m=[r for r in data(5,'measurements') if (r['n'],r['span'],r['m_max'],r['T'])==('32','68','3','768')]
limits=data(5,'limits')
assert len(limits)==33 and len(m)==363
for t in limits:
    rows=[r for r in m if r['w']==t['w']]
    x=32/col(rows,'R')
    a,b=np.linalg.lstsq(np.column_stack([1+0*x,x*x,x**3]),np.array([col(rows,'A'),col(rows,'B')]).T,rcond=None)[0][0]
    same([a,b,b/a],[float(t[k]) for k in ('A','B','K')])
    assert b>a>0 and t['valid']=='True'
same(float(next(r for r in limits if float(r['w'])==.7)['K']),4.876296454424899)
assert max(col(data(5,'holdout'),'rel_K'))<1.61e-6
sym=data(6,'symmetry')
rev=max(max(col(sym,k)) for k in ('Aplus_Bminus','Bplus_Aminus','K_product','K_zero','A0_B0'))
assert len(sym)==1584 and rev<2.47e-13 and summary(6)['all_pass']
print(f'Far-field B/A = 4.876296 at omega=0.7, reversal/null residual {rev:.3g}')

# Differentiate the contrast and locate the largest measured difference.
f=[r for r in data(7,'transfers') if r['R']=='inf' and float(r['w'])==.7]
D={float(r['C']):(float(r['B'])-float(r['A']))/(float(r['B'])+float(r['A'])) for r in f}
h=1/160
s=(8*(D[h]-D[-h])-(D[2*h]-D[-2*h]))/(12*h)
same(s,.9222802464316198)
assert summary(7)['linear_band'] and summary(8)['controls_ok']
t=[r for r in data(8,'transfers') if r['R']=='inf' and float(r['w'])==.7]
c=col(t,'C')
v=col(t,'B')-col(t,'A')
j=int(v.argmax())
same([c[j],v[j]],[.6375,.00024307198294726235])
a,b,_=np.polyfit(c[j-1:j+2],v[j-1:j+2],2)
same(-b/(2*a),.6348613906977164)
print(f'Slope {s:.8f}, sampled peak C={c[j]}, vertex {-b/(2*a):.6f}')
assert summary(9)['goal_met'] and sum(col(data(9,'slopes'),'err_linear')<=.02)==28
assert max(col(data(9,'slopes'),'err_cubic'))<.00073
# Derive the slope from complex amplitude ratios, independently of the energy expansion.
amp=np.loadtxt(phase(9)/'results/amplitudes.csv',delimiter=',',skiprows=1)
r=amp[(amp[:,2]==.01)&(amp[:,3]==384)&(abs(amp[:,1])<=.0125)&(amp[:,1]!=0)]
a1,a3,b1,b3=(r[:,4:12:2]+1j*r[:,5:12:2]).T
d0=(abs(b1)**2-abs(a1)**2)/(abs(b1)**2+abs(a1)**2)
dc=d0+.01*(1-d0*d0)*(b3/b1-a3/a1).real
for row in data(9,'slopes'):
    mask=r[:,0]==float(row['w'])
    x=r[mask,1]
    assert len(x)==4
    slopes=np.linalg.lstsq(np.column_stack([x,x**3]),np.column_stack([d0[mask],dc[mask]]),rcond=None)[0][0]
    same(slopes,[float(row['s_linear']),float(row['s_cubic'])])
print("Verified linear and cubic slopes from the complex amplitudes at all 33 frequencies.")
# Independent angular-channel fits, odd polynomial in C and cubic coefficients.
subprocess.run([sys.executable,'-B','crosscheck.py'],cwd=phase(10),check=True)
guards=data(10,'controls')
assert len(guards)==15 and all(t['valid']=='True' for t in guards)
for t in guards:
    if int(t['angles'])==64:
        assert float(t['energy'])<=.001 and float(t['spectral'])<=5e-4 and float(t['leakage'])<=1e-4
levels=[.05,.10,.12,.14,.145,.148,.1481]
for R in ('inf','64'):
    rows=[r for r in data(10,'slopes') if r['R']==R]
    assert len(rows)==231 and max(levels)<4/27
    for e in levels:
        y=[r for r in rows if float(r['epsilon'])==e]
        same(col(y,'w'),np.arange(20,53)/40)
        E=abs(col(y,'s_cubic')/col(y,'s_GPU')-1)
        same(E,col(y,'error'))
        margin=E+3*(col(y,'u_GPU')+col(y,'u_Born'))/abs(col(y,'s_GPU'))
        same(margin,col(y,'error_margin'))
        assert all(r['valid']=='True' for r in y) and max(E)<=.02 and max(margin)<=.02
    print(f'R={R}: 231/231 within 2%, maximum {100*max(col(rows,"error")):.6f}%')
print("All ten phases passed the public checks.")
