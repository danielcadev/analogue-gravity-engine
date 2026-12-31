"""Frozen tests and tabulation of the main result and all control estimates."""
import csv, json, io, sys, subprocess
import numpy as np
from pathlib import Path
from simulate import cases, levels, modes, background
from extract import reduced, omega, base, ticks, coarse, orders, inputs

tests={}
def test(desc,ok):
    tests[desc]=bool(ok)
    if not ok: print("FAIL",desc)

def save(file,text):
    p=Path("results")/file
    if "--check" in sys.argv:
        if p.read_text()!=text: raise SystemExit(f"Output mismatch: {file}")
    else:
        p.write_text(text)

def table(file,header,rows):
    fp=io.StringIO()
    writer=csv.writer(fp,lineterminator="\n")
    writer.writerow(header.split(","))
    writer.writerows(rows)
    save(file,fp.getvalue())

def load(c,n):
    with np.load(reduced(c,n)) as fp:
        a=dict(fp)
    assert all(np.isfinite(v).all() for v in a.values())
    assert a["energy"].shape==(len(modes(c))*2*49,8)
    assert a["main_G"].shape==(len(omega),2 if c=="C" else 4)
    return a

def geom(c,n):
    e,d=cases[c]
    r=.625+np.arange(12*n+1)[:,None]/n
    theta=np.arange(2*n)*np.pi/n
    v,o,vr,orr,va,oa,x=background(r,theta,e,d)
    # div(v), axial curl, and conservation of mean flux and circulation.
    scale=max(np.max(abs(a)) for a in (vr+v/r+oa,2*o+r*orr-va/r,
              (r*v).mean(axis=1)+1,(r*r*o).mean(axis=1)-1))
    return float(scale)

def report(which):
    ref=np.where(ticks==4000)[0][0]
    outside=omega>1
    gridrows=[]; energyrows=[]; scan=[]; transfers=[]; peaks=[]
    summary={}
    for c in which:
        D=[load(c,n) for n in levels]
        g=[x["main_G"][:,0] for x in D]
        F=D[2]
        z=g[2]
        rms=[np.sqrt(np.mean(((b-a)[coarse])**2)) for a,b in zip(g,g[1:])]
        p=np.log2(rms[0]/rms[1])
        test(c+" convergence",p>=2 or max(rms)<1e-7)
        for n,d,y in zip(levels,D,g):
            energyrows.extend([c,n,*row] for row in d["energy"])
            e=[np.max(abs(d["energy"][d["energy"][:,1]==j,-1])) for j in (0,1)]
            cond=max(float(d[k+"_cond"].max()) for k in ("main","near","less","short"))
            closure=max(float(d[k+"_closure"]) for k in ("main","near","less","short"))
            flow=geom(c,n)
            test(f"{c} {n} flow",flow<1e-12 and all(-1/r+cases[c][0]/r**3+cases[c][1]/r**4 < -1
                                                   for r in (.625,.75)))
            test(f"{c} {n} linear system",cond<1.e5 and closure<=1e-9)
            if n==64:
                test(c+" temporal energy",max(e)<=.001)
                if c=="C":
                    cross=np.sum(np.delete(d["main_eta"][base,:,0],6))+d["main_tail"][base,0]
                    test("C no mixing",cross<1e-16)
                    test("C peak",abs(y[base]-.21238)<=1e-4 and abs(max(y[coarse])-.21238)<=1e-4)
                if c in ("Q5","Q10"):
                    test(c+" parity",max(d["main_eta"][base,7,0],d["main_eta"][base,6,2])<1e-16)
            ix=y.argmax()
            gridrows.append([c,n,(12*n+1),2*n,960*n,omega[ix],y[ix],y[base],y[ref],*e,cond,closure,flow])
            scan.extend([c,n,w,y[i],d["near_G"][i,0],d["short_G"][i,0],d["less_G"][i,0],
                         d["main_F0"][i,0],d["main_F1"][i,0],d["main_residual"][i,0],
                         *d["main_eta"][i,:,0],d["main_tail"][i,0]] for i,w in enumerate(omega))
        delta=dict(mesh=abs(z-g[1]),radius=abs(z-F["near_G"][:,0]),time=abs(z-F["short_G"][:,0]),
                   truncation=abs(z-F["less_G"][:,0]),incoming=F["main_residual"][:,0],
                   current=np.maximum(abs(z-F["main_F0"][:,0]),abs(z-F["main_F1"][:,0])))
        limits=dict(mesh=.0005,radius=.001,time=.0005,truncation=.0005,incoming=.0001,current=.0005)
        for k,v in delta.items(): test(c+" "+k,max(v)<=limits[k])
        envelope=np.maximum(1.e-7,np.max(list(delta.values()),axis=0))
        ip=int(np.argmax(z))
        ix=int(np.where((z[:-1]>0)&(z[1:]<=0))[0][0])
        root=omega[ix]+(omega[ix+1]-omega[ix])*z[ix]/(z[ix]-z[ix+1])
        positive=outside & (z>3*envelope) & (g[1]>0) & (F["near_G"][:,0]>0) & (
                 F["short_G"][:,0]>0) & (F["main_F0"][:,0]>0) & (F["main_F1"][:,0]>0)
        diff=z[ip]-summary.get("C",{}).get("peak",z[ip])
        margin=3*(envelope[ip]+summary.get("C",{}).get("uncertainty",0.))
        row=dict(peak=z[ip],w_peak=omega[ip],peak_coarse=z[coarse].max(),G070=z[base],G1=z[ref],
                 change=diff,threshold=margin,resolved=bool(abs(diff)>margin),uncertainty=envelope[ip],
                 root=root,bracket=omega[ix:ix+2].tolist(),above_max=max(z[outside]),
                 n_above=int(outside.sum()),above_detected=omega[positive].tolist(),
                 rms=rms,order=p,energy=e,control_max={k:v.max() for k,v in delta.items()},
                 control_at_peak={k:v[ip] for k,v in delta.items()},main_1=F["main_eta"][base,6,0],
                 converted=F["main_tail"][base,0]+sum(np.delete(F["main_eta"][base,:,0],6)))
        summary[c]=row
        peaks.append([c,*cases[c],omega[ip],z[ip],diff,margin,row["resolved"],z[base],z[ref],
                      root,omega[ix],omega[ix+1],max(z[outside]),int(positive.sum()),*rms,p,*e])
        for src,dst in [(1,-1),(-1,1),(1,2),(2,1),(1,3),(3,1)]:
            if src not in modes(c): continue
            j=inputs.index(src)
            def val(data,key): return data[key+"_eta"][base,dst+5,j]
            vals=[val(d,"main") for d in D]+[val(F,k) for k in ("near","short","less")]
            resid=F["main_residual"][base,j]
            tol=3*max([1e-16]+[abs(vals[2]-x) for x in vals[1:]])
            transfers.append([c,src,dst,*vals,resid,tol,vals[2]>tol and resid<1e-4])
        print(c, "p",round(p,4),"Gmax",round(max(z),10),"dG",round(diff,10),"3u",round(margin,10),
              "root",round(root,9),"above",positive.sum(),"energy",max(e))
    if "--partial" in sys.argv: return
    table("grids.csv","case,n,nr,ntheta,steps,wpeak,Gpeak,G070,G1,Eall,Einner,cond,closure,flow",gridrows)
    table("energy.csv","case,n,source,interval,t,E,Fleft_integral,Fright_integral,scale,residual",energyrows)
    table("spectra.csv","case,n,w,G,G8,G160,Gno5,F0625,F075,leak,"+
          ",".join("out"+str(m) for m in orders)+",higher",scan)
    table("peaks.csv","case,eps,delta,wpeak,Gpeak,change,three_u,resolved,G070,G1,cross,lo,hi,"
          "above_max,above_detected,rms16_32,rms32_64,order,Eall,Einner",peaks)
    table("transfer.csv","case,input,output,n16,n32,n64,r8,t160,no5,incoming_residual,three_u,resolved",transfers)
    save("summary.json",json.dumps(dict(results=summary,checks=tests),indent=2,allow_nan=False)+"\n")
    print(sum(tests.values()),"/",len(tests),"checks")
    if not all(tests.values()): raise SystemExit(1)

if __name__=="__main__":
    assert __debug__ and len(omega)==271 and np.all(np.diff(omega)>0)

    if "--partial" in sys.argv:
        report([c for c in cases if reduced(c,64).is_file()])
    else: report(list(cases))
