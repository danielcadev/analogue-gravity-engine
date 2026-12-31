"""Conversion of acoustic energy as a function of circulation. See ../METHODS.md."""
from pathlib import Path
import csv, io, json, sys
import numpy as np
from simulate import controls, spins, h, omega, radii, modes, windows, new
from extract import extract

def fit(rings, short=False):
    # Separate least-squares fits to A and B, never fit their ratio.
    keep=radii >= (32 if short else 24)
    x=32/radii[keep]
    X=np.column_stack([np.ones_like(x),x*x] if short else [np.ones_like(x),x*x,x**3])
    return np.array([np.linalg.lstsq(X,y[keep],rcond=None)[0][0] for y in rings])

def measure(n,c,raw,energy):
    rows=list(extract(n,c,energy))
    raw.extend(rows)
    y=np.array([[r["A"],r["B"]] for r in rows]).reshape(2,len(omega),len(radii),2)
    limits=np.array([fit(t) for t in y])
    return np.concatenate((y,limits[:,:,None]),axis=2)

def symmetry(grid):
    out=[]
    for n in (16,32):
        for c in (0,h,2*h,4*h,1):
            pos,neg=grid[n,c],grid[n,-c]
            err=abs(pos-neg[...,::-1])/np.maximum(abs(pos),abs(neg[...,::-1]))
            K=pos[...,1]/pos[...,0]
            product=K*neg[...,1]/neg[...,0] if c else K
            out.append(dict(n=n,C=c,comparisons=K.size,swap_A=err[...,0].max(),
                            swap_B=err[...,1].max(),K_error=abs(product-1).max()))
    return out

def sensitivity(q,floor=1e-12):
    return max(floor,np.max(abs(q[1:]-q[0])))

def tangent(q,target):
    E=abs(q/target-1)
    u=sensitivity(E)
    flag="inside" if E[0]+3*u<=.01 else ("outside" if E[0]-3*u>.01 else "undetermined")
    return E[0],u,flag

def scale(R,w,cases,cs=spins):
    # Rows in each group: primary, grid change, window change, optional fit change.
    A,B=cases.T
    K=B/A
    D=(B-A)/(B+A)
    i=cs.index
    def slope(t): return (D[i(t)]-D[i(-t)])/(2*t)
    d1,d2,d4=[slope(t) for t in (h,2*h,4*h)]
    s=(4*d1-d2)/3
    u_s=max(sensitivity(s),abs(s[0]-(4*d2[0]-d4[0])/3))
    p=np.log2(abs(2*d2/d1))
    u_p=sensitivity(p)
    rows=[]
    for j,c in enumerate(cs):
        r=dict(R=R,w=w,C=c)
        for k,y in [("A",A),("B",B),("K",K),("D",D),("B_minus_A",B-A)]:
            r[k]=y[j,0]
            r["u_"+k]=sensitivity(y[j],1e-16 if k in ("A","B","B_minus_A") else 1e-12)
        r["resolved"]=all(r[k]>3*r["u_"+k] and r["u_"+k]<=.01*r[k] for k in ("A","B"))
        if c:
            r["E_D"],r["u_E_D"],r["test_D"]=tangent(D[j],s*c)
            r["E_K"],r["u_E_K"],r["test_K"]=tangent(K[j]-1,2*s*c)
        if c>0:
            step=abs(D[j])-abs(D[j-1])
            u=sensitivity(step)
            r.update(step=step[0],u_step=u,trend=int(np.sign(step[0])) if abs(step[0])>3*u else 0)
        rows.append(r)
    local=[r for r in rows if 0<abs(r["C"])<=4*h]
    pos=[r for r in rows if r["C"]>0]
    ok=(abs(s[0])>3*u_s and u_s<=.01*abs(s[0]) and d1[0]*d2[0]>0 and d1[0]*d4[0]>0
        and abs(p[0]-1)+3*u_p<=.02 and all(r["resolved"] and r["test_D"]=="inside" for r in local))
    peak=max(pos,key=lambda r:abs(r["D"]))
    summary=dict(R=R,w=w,s=s[0],u_s=u_s,d_h=d1[0],d_2h=d2[0],d_4h=d4[0],p=p[0],u_p=u_p,
                 max_E_local=max(r["E_D"] for r in local),
                 max_E_plus_3u=max(r["E_D"]+3*r["u_E_D"] for r in local),
                 linear=bool(ok),increasing=all(r["trend"]==1 for r in pos),
                 C_peak=peak["C"],D_peak=peak["D"])
    for key in ("D","K"):
        last=0
        for r in pos:
            if r["test_"+key]!="inside": break
            last=r["C"]
        summary["last_in_"+key]=last
        summary["first_out_"+key]=next((r["C"] for r in pos if r["test_"+key]=="outside"),None)
    return summary,rows

def analyze_grid(grid,cs=spins):
    scalings,transfers=[],[]
    for R,j in [(64,-2),("inf",-1)]:
        choices=[np.array([grid[n,c][it,:,j] for c in cs]) for n,it in [(32,0),(16,0),(32,1)]]
        if R=="inf": choices.append(np.array([fit(grid[32,c][0,:,:-1],True) for c in cs]))
        for iw,w in enumerate(omega):
            summary,rows=scale(R,w,np.array(choices)[:,:,iw,:],cs)
            scalings.append(summary)
            transfers.extend(rows)
    return scalings,transfers

def summarize(raw,energy,errors,rows,scaling):
    ref={(r["R"],float(r["w"]),float(r["C"])):r for r in csv.DictReader(Path("../phase6/results/transfers.csv").read_text().splitlines())}
    err=[abs(a[k]/float(ref[str(a["R"]),a["w"],a["C"]][k])-1)
         for a in rows if a["C"] in controls for k in ("A","B","K")]
    assert len(err)==3*len(ref)==594
    summary={}
    for n in (16,32):
        data=[r for r in raw if r["n"]==n]
        q={k:max(r[k] for r in data) for k in ("cond","closure","spectral","leakage")}
        q["energy"]=max(r["max_abs"] for r in energy if r["n"]==n)
        q["over_0.001"]=sum(r["max_abs"]>.001 for r in energy if r["n"]==n)
        q["new_energy"]=max(r["max_abs"] for r in energy if r["n"]==n and r["C"] in new)
        summary[n]=q
    band={}
    for R in (64,"inf"):
        group=[r for r in scaling if r["R"]==R]
        band[R]=dict(linear=sum(r["linear"] for r in group),increasing=sum(r["increasing"] for r in group),
                     s_range=[min(r["s"] for r in group),max(r["s"] for r in group)],
                     max_rel_u_s=max(r["u_s"]/abs(r["s"]) for r in group),
                     p_range=[min(r["p"] for r in group),max(r["p"] for r in group)],
                     max_E_local=max(r["max_E_local"] for r in group),
                     max_E_plus_3u=max(r["max_E_plus_3u"] for r in group),
                     primary=next(r for r in group if r["w"]==.7))
    q=summary[32]
    worst=max(r[k] for r in errors for k in ("swap_A","swap_B","K_error"))
    checks=dict(symmetric=worst<=1e-8,phase6=max(err)<=1e-8,resolved=all(r["resolved"] for r in rows),
                condition=max(g["cond"] for g in summary.values())<1e5,
                closure=max(g["closure"] for g in summary.values())<=1e-9,
                energy=q["energy"]<=.001,spectral=q["spectral"]<=5e-4,leakage=q["leakage"]<=1e-4)
    return dict(new_runs=len(new)*8,previous_runs=len(controls)*8,frequencies=len(omega),
                symmetry_tests=sum(r["comparisons"] for r in errors),max_symmetry_error=worst,
                phase6_relative=max(err),quality=summary,checks=checks,all_controls=all(checks.values()),
                linear_band=all(checks.values()) and all(r["linear"] for r in scaling),band=band)

def save(file,data,check):
    p=Path("results")/file
    if check:
        if p.read_text()!=data: raise ValueError(f"Mismatch in {p}")
    else: p.write_text(data)

def main(check):
    raw,energy=[],[]
    grid={(n,c):measure(n,c,raw,energy) for n in (16,32) for c in spins}
    assert len(energy)==152 and len(raw)==27588
    errors=symmetry(grid)
    scaling,rows=analyze_grid(grid)
    assert len(rows)==1254 and len(scaling)==66
    result=summarize(raw,energy,errors,rows,scaling)
    for name,table in [("measurements",raw),("energy",energy),("symmetry",errors),
                       ("transfers",rows),("scaling",scaling)]:
        assert all(np.isfinite(v) for r in table for v in r.values() if v is not None and not isinstance(v,str))
        buf=io.StringIO()
        fields=list(dict.fromkeys(k for r in table for k in r))
        writer=csv.DictWriter(buf,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
        save(name+".csv",buf.getvalue(),check)
    report=json.dumps(result,indent=2,allow_nan=False,default=lambda x:x.item())+"\n"
    save("summary.json",report,check)
    print(report,end="")
    if not result["all_controls"]: sys.exit("Check numerical controls")

if __name__=="__main__": main("--check" in sys.argv)
