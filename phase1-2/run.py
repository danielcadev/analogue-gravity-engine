"""Prepare identical FP64 inputs, select a CPU baseline and run the frozen loads."""
import os, sys, subprocess, statistics
from pathlib import Path
import numpy as np

CASES = {"inside":160, "outside":160, "s20":20, "s40":40, "s80":80}
ENV = dict(os.environ, OMP_PROC_BIND="spread", OMP_PLACES="cores", OMP_WAIT_POLICY="active",
           OMP_DYNAMIC="false", OPENBLAS_NUM_THREADS="1")
HEADER = "case,threads,repeat,steps,angles,resident_s,with_copy_s\n"

def prepare():
    for name, n in CASES.items():
        causal = n == 160
        a = 64 if causal else 8*n//5
        r = 0.5+np.arange((2 if causal else 8)*n+1)/n
        th = 2*np.pi*np.arange(a)/a
        z = (np.arange(2*(1600 if causal else 512*n)+1)/(8*n)-13.5)/1.5
        force = (z**4-6*z**2+3)*np.exp(-0.5*z*z) if not causal else z*0.
        state = np.zeros((len(r),3,a))
        if causal:
            center = 0.8 if name=="inside" else 1.2
            state[:,0,:] = np.maximum(0,1-((r-center)/0.125)**2)[:,None]**6
        with open("work/"+name+".in","wb") as fp:
            for x in (np.cos(th)+0.6*np.cos(2*th),force,1/r,state):
                x.astype("<f8").tofile(fp)

def invoke(device,name,threads,mode,log,prefix):
    args = ["work/"+device,str(CASES[name]),name,str(threads),mode,"work/"+prefix]
    if device=="gpu":
        args=["python3","-B","../rocm.py"]+args
    p = subprocess.Popen(args,env=ENV,stdout=subprocess.PIPE,text=True)
    times=[]
    for line in p.stdout:
        print(device,mode,line.strip(),flush=True)
        log.write(line)
        log.flush()
        fields=line.split(",")
        if int(fields[2])>0:
            times.append(float(fields[5]))
    if p.wait(): raise RuntimeError(args)
    return statistics.median(times)

def tune():
    with open("results/pilots.csv","w") as log:
        log.write(HEADER)
        for case in ("s20","s40","s80"):
            for threads in (2,4,8,16):
                invoke("cpu",case,threads,"pilot",log,"pilot")

def selection(case):
    if CASES[case]==160: return 8
    data=[x.split(",") for x in Path("results/pilots.csv").read_text().splitlines()[1:]]
    def median(k):
        return statistics.median(float(x[5]) for x in data
                                 if x[0]==case and int(x[1])==k and int(x[2])>0)
    return min((2,4,8,16),key=median)

def run(device):
    with open("results/"+device+".csv","w") as log:
        log.write(HEADER)
        for name,n in CASES.items():
            invoke(device,name,selection(name) if device=="cpu" else 0,
                   "bench" if n!=160 else "once",log,device)

if __name__=="__main__":

    for action in sys.argv[1:]:
        if action=="prepare": prepare()
        elif action=="tune": tune()
        elif action in ("cpu","gpu"): run(action)
        else: raise SystemExit("run.py prepare tune cpu | gpu")
