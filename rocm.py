"""Use ROCm on PATH or run the pinned read-only image via Bubblewrap."""
import json, os, sys
from pathlib import Path
# Default to an installed ROCm toolchain. Set AGE_ROCM=image for the recorded setup.
if os.environ.get("AGE_ROCM","system") != "image":
    os.execvp(sys.argv[1],sys.argv[1:])
project = Path.cwd()
storage = Path.home()/".local/share/containers/storage"
digest = "sha256:a3b65813621095e3389269417e963725b59310184588c9d2490d44e6e83fa01c"
images = json.loads((storage/"overlay-images/images.json").read_text())
layers = {l["id"]:l for l in json.loads((storage/"overlay-layers/layers.json").read_text())}
layer = next(im["layer"] for im in images if im.get("digest")==digest)
paths = []
while layer:
    paths.append(str(storage/"overlay"/layer/"diff"))
    layer=layers[layer].get("parent")
args = ["bwrap","--die-with-parent","--unshare-user","--unshare-pid","--unshare-net","--unshare-ipc"]
for source in reversed(paths): args+=["--overlay-src",source]
args+=["--ro-overlay","/","--proc","/proc","--dev","/dev","--ro-bind","/sys","/sys"]
for device in ["/dev/kfd","/dev/dri/renderD128"]: args+=["--dev-bind",device,device]
args+=["--ro-bind",str(project),"/mnt","--bind",str(project/"work"),"/mnt/work",
       "--bind",str(project/"work/tmp"),"/tmp","--bind",str(project/"work/cache"),"/var/tmp",
       "--chdir","/mnt","--clearenv"]
env=dict(HOME="/mnt/work",TMPDIR="/tmp",XDG_CACHE_HOME="/var/tmp", ROCM_PATH="/opt/rocm-7.2.0",
         PATH="/opt/rocm-7.2.0/bin:/opt/rocm-7.2.0/llvm/bin:/usr/bin:/bin",
         LD_LIBRARY_PATH="/opt/rocm-7.2.0/lib", OMP_NUM_THREADS="1")
for k,v in env.items(): args+=["--setenv",k,v]
os.execv("/usr/bin/bwrap",args+["--",*sys.argv[1:]])
