"""Fit the two converted energy fractions without reading any extended-domain run."""
import csv, io
from pathlib import Path
import numpy as np
from simulate import omega, radii
from extract import extract

keys=("A","B","K")
train=radii(68)
reserved=radii(84)[len(train):]

def data(rows,T=768):
    return np.array([[r[k] for k in keys] for r in rows if r["T"]==T]).reshape(len(omega),-1,3)

def design(R,powers):
    x=np.array(R,dtype=float)
    return np.column_stack([(32/x)**p for p in (0,*powers)])

def fit(y,rmin=24,powers=(2,3)):
    # Columns A, B and direct K. The third coefficient series is a sensitivity check.
    keep=train>=rmin
    X=design(train[keep],powers)
    return np.array([np.linalg.lstsq(X,a[keep],rcond=None)[0] for a in y[:,:len(train)]])

def ratio(y):
    a=y.copy()
    a[...,2]=a[...,1]/a[...,0]
    return a

def predict(coeff,R):
    return ratio(design(R,(2,3))@coeff)

def csv_file(name,rows,check=False):
    buf=io.StringIO()
    fields=list(dict.fromkeys(k for r in rows for k in r))
    writer=csv.DictWriter(buf,fieldnames=fields,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    p=Path("results")/(name+".csv")
    if check:
        if p.read_text()!=buf.getvalue(): raise ValueError(f"Mismatch in {p}")
    else: p.write_text(buf.getvalue())

def forecast(coeff,check=False):
    values=predict(coeff,reserved)
    rows=[]
    for iw,w in enumerate(omega):
        for i,R in enumerate(reserved):
            rows.append(dict(w=w,R=R,**dict(zip(keys,values[iw,i]))))
    csv_file("forecast",rows,check)

if __name__=="__main__":
    main=list(extract(32,68,8,False,{}))
    forecast(fit(data(main)))
