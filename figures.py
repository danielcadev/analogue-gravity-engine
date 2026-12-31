"""Regenerate the paper figures using only the distributed numerical tables."""
import csv,os
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

os.chdir(Path(__file__).resolve().parent)
mpl.rcParams.update({'font.size':8.5,'font.family':'DejaVu Sans','axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.75,'axes.labelpad':4,'axes.titlesize':9.5,
    'legend.frameon':False,'legend.fontsize':7.6,'legend.handlelength':1.8,
    'legend.borderaxespad':.35,'legend.labelspacing':.26,'xtick.labelsize':7.7,
    'ytick.labelsize':7.7,'xtick.major.size':3,'ytick.major.size':3,'lines.linewidth':1.45,
    'text.color':'#182c3c','axes.labelcolor':'#182c3c','axes.edgecolor':'#4a6171',
    'xtick.color':'#344d60','ytick.color':'#344d60','pdf.fonttype':42})
blue,red,green,gray='#125b97','#c04c18','#008274','#536477'
def rows(stage,name,**f):
    with open(f'phase{stage}/results/{name}.csv') as stream:
        return [r for r in csv.DictReader(stream) if all(r[k]==str(v) for k,v in f.items())]
def val(t,k):
    return np.array([float(r[k]) for r in t])
def panels(names):
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.86))
    fig.subplots_adjust(left=.088,right=.981,top=.85,bottom=.182,wspace=.33)
    for index,(ax,name) in enumerate(zip(axes,names)):
        ax.set_title(f"({'ab'[index]})  {name}",loc="left",fontweight='semibold',pad=8)
        ax.grid(axis='y',color='#dce4ea',lw=.55)
        ax.set_axisbelow(True)
    return axes
def finish(stem):
    plt.savefig(f'figures/{stem}.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.savefig(f'figures/{stem}.png',dpi=240)
    plt.close()

a,b=panels(['Circular energy gain','Quadrupolar conversion'])
a.axhline(0,color=gray,lw=.85)
a.axvline(1,lw=.8,ls='--',color=gray)
for m,c,mk in [(1,blue,'o'),(2,red,'s')]:
    q=rows('1-2','cpu_80_spectrum',r=6,m=m)
    x=val(q,'w')/m
    a.plot(x,100*val(q,'G_ODE'),color=c)
    a.plot(x,100*val(q,'G'),mk,ms=2.8,mec=c,mew=.8,mfc='white',label=fr'$m={m}$')
a.set(xlabel=r'Frequency $\omega/(m\Omega_H)$',ylabel=r'Gain $G$ (%)',xlim=(.38,1.106),ylim=(-10,24))
a.set_xticks([.4,.5,.6,.7,.8,.9,1,1.1])
a.legend(loc='lower left',ncol=2)
q=rows(4,'measurements',n=32,span=34,T=320,R=32,m_max=3)
e=val(q,'epsilon')
for key,label,c,marker in [('-1_to_1',r'$-1\to+1$',red,'s'),('1_to_-1',r'$+1\to-1$',blue,'o'),
                            ('3_to_1',r'$+3\to+1$',green,'^'),('1_to_3',r'$+1\to+3$',gray,'D')]:
    y=val(q,key)*1e6
    b.loglog(e,y[0]*(e/e[0])**2,color=c,lw=1.2)
    b.plot(e,y,marker,ms=3.85,mfc='white',mec=c,mew=.9,label=label)
b.set(xlabel=r'Deformation $\varepsilon$',ylabel='Converted energy (ppm)',ylim=(.018,870),xlim=(.0108,.117))
b.set_xticks([.0125,.025,.05,.1],['0.0125','0.025','0.05','0.10'])
b.xaxis.set_minor_formatter(NullFormatter())
b.legend(ncol=2,loc='upper left',columnspacing=.55,handletextpad=.1)
finish('scattering')

a,b=panels(['Detector distance','Circulation at fixed frequency'])
q=rows(5,'measurements',span=68,n=32,T=768,epsilon=0.1,m_max=3,w=0.7)
r=val(q,'R')
def design(r):
    return np.column_stack((np.ones_like(r),(32/r)**2,(32/r)**3))
coef=np.linalg.lstsq(design(r),np.array([val(q,k) for k in ('A','B')]).T,rcond=None)[0]
rr=np.linspace(24,82,220)
A,B=(design(rr)@coef).T
a.plot(rr,B/A,color=blue,label='Fit to both channels')
a.plot(r,val(q,'K'),'o',ms=3.7,mec=blue,mfc='white',label='Fit sample')
t=rows(5,'holdout',w=0.7)
a.plot(val(t,'R'),val(t,'obs_K'),'s',ms=3.3,color=red,label='Held out')
K=coef[0,1]/coef[0,0]
a.axhline(K,ls='--',color=gray,lw=1.05)
a.text(25,K+.0031,fr'$K_\infty={K:.4f}$',color=gray,fontsize=8)
a.set(xlabel=r'Detector radius $R$',ylabel=r'Energy ratio $K=B/A$',xlim=(21,83),ylim=(4.819,4.887))
a.set_xticks([24,32,40,48,56,64,72,80])
a.legend(loc='lower right')
q=[r for r in rows(8,'transfers',R='inf',w=.7) if float(r['C'])>=0]
x,y=val(q,'C'),val(q,'delta')*1e6
t=[r for r in rows(8,'born',R=384,w=.7,dr='0.010') if float(r['C'])>=0]
assert len(x)==len(t)
b.plot(val(t,'C'),1e4*(val(t,'B_over_e2')-val(t,'A_over_e2')),color=red,label='First order')
b.plot(x,y,'o',mfc='white',mec=blue,ms=3.75,label='2D extrapolation')
b.set(xlabel=r'Circulation $C$',ylabel=r'Energy difference $B-A$ (ppm)',xlim=(-.035,1.54),ylim=(-8,277))
b.annotate(r'$C_{\rm fit}=0.635$',xy=(.6375,243.072),xytext=(.93,256),
           arrowprops={'arrowstyle':'-','color':gray,'lw':.8},fontsize=8)
b.legend(loc='lower center',ncol=2,handletextpad=.25,columnspacing=.7)
finish('conversion')

a,b=panels(['Weak-circulation response','Worst error over 33 frequencies'])
q=rows(9,'slopes')
w=val(q,'w')
a.plot(w,val(q,'s_linear'),ls='--',color=red,label='First order')
a.plot(w,val(q,'s_cubic'),color=blue,label='Cubic')
a.plot(w,val(q,'s_GPU'),'o',ms=3.3,mec=green,mfc='white',mew=.85,label='2D extrapolation')
a.set(xlabel=r'Angular frequency $\omega$',ylabel=r'Contrast slope $s$',xlim=(.48,1.32),ylim=(.865,1.01))
a.set_xticks(np.arange(.5,1.31,.2))
a.legend(loc='upper right')
q=rows(10,'summary',R='inf')
u=100*val(q,'max_margin')
v=100*val(q,'max_error')
y=np.arange(len(q))
b.axvline(2,lw=1.05,ls='--',color=red)
b.hlines(y,v,u,color=gray,lw=1.15)
b.plot(v,y,'o',color=blue,ms=4.5,label='Maximum')
b.plot(u,y,'|',color=green,ms=8,mew=1.5,label='With margin')
b.set(xscale='log',xlim=(.004,3),ylim=(6.55,-1.75),xlabel='Relative error (%)',ylabel=r'Deformation $\varepsilon$')
b.set_yticks(y,[f'{e:.4f}' for e in val(q,'epsilon')])
b.set_xticks([.01,.03,.1,.3,1,2],['0.01','0.03','0.1','0.3','1','2'])
b.xaxis.set_minor_formatter(NullFormatter())
b.legend(loc='upper left',ncol=2,handlelength=.8,handletextpad=.35,columnspacing=1)
b.text(1.8,-.12,'2% limit',ha='right',fontsize=7.7,color=red)
finish('born')
