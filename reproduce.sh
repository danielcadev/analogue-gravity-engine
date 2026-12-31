#!/usr/bin/env bash
# Work only in a new tree. Linux, Bash, G++ with OpenMP, Python 3 and NumPy.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:---cpu}
case "$mode" in
    --cpu|--full) ;;
    --fields) fields=$(realpath "$2") ;;
    *) echo "Usage: bash reproduce.sh --cpu | --full | --fields RUN_DIRECTORY" >&2; exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
src=$PWD
mkdir -p work
root=$(mktemp -d "$src/work/run.XXXXXX")
echo "Replay directory: $root"
cp rocm.py "$root/"
for dir in phase*; do
    mkdir -p "$root/$dir/results"
    cp "$dir"/*.{cpp,py} "$root/$dir/"
    for f in "$dir"/*.hip "$dir"/*.hpp; do if [[ -f $f ]]; then cp "$f" "$root/$dir/"; fi; done
    if [[ $mode == --cpu ]]; then cp -R "$dir/results" "$root/$dir/"; fi
done
cd "$root"
for dir in phase*; do mkdir -p "$dir"/work/{cache,tmp,data}; done
cxx() { g++ -std=c++17 -O3 -ffp-contract=off -Wall -fopenmp "$@"; }
hip() { python3 -B ../rocm.py "$@"; }
prepare() {
    export TMPDIR="$PWD/work/tmp"
    if [[ $mode == --fields ]]; then
        # A previous full replay can be reanalyzed without a GPU.
        cp --reflink=auto "$fields/$1"/work/data/*.npz work/data/
    fi
}
(
    cd phase1-2
    export TMPDIR="$PWD/work/tmp"
    cxx radial.cpp -o work/radial
    work/radial > results/radial.csv
    if [[ $mode == --full ]]; then
        cxx -march=native engine.cpp -o work/cpu
        python3 run.py prepare tune cpu
        python3 verify.py --cpu
        hip hipcc --version > results/hip.txt
        hip rocminfo | grep -E 'Marketing Name|Name:.*gfx|Runtime Version' >> results/hip.txt
        hip hipcc -x hip --offload-arch=gfx1200 -std=c++17 -O3 -ffp-contract=off engine.cpp -o work/gpu
        python3 run.py gpu
    elif [[ $mode == --fields ]]; then
        cp --reflink=auto "$fields/phase1-2"/work/{cpu,gpu}_*.bin work/
        cp "$fields/phase1-2"/results/{pilots.csv,cpu.csv,gpu.csv,hip.txt} results/
    fi
    if [[ $mode != --cpu ]]; then python3 verify.py; fi
)
(
    cd phase8
    export TMPDIR="$PWD/work/tmp" OMP_NUM_THREADS=4
    sed '/^int main()/,$d' port.cpp > work/wave.hpp
    cxx born.cpp -o work/born
    cxx overlap.cpp -o work/overlap
    python3 -c 'from simulate import allspins,omega; [print(c,w) for c in allspins for w in omega]' | work/born > results/born.csv
    python3 -c 'from simulate import allspins; print(*allspins)' | work/overlap > results/overlap.csv
)
(
    cd phase9
    export TMPDIR="$PWD/work/tmp"
    cxx cubic.cpp -o work/cubic
    work/cubic > results/amplitudes.csv
)
if [[ $mode != --cpu ]]; then
    for p in 3 4 5 6 7 8 9 10; do (
        cd "phase$p"
        if [[ $p == 9 ]]; then python3 analyze.py; exit 0; fi
        prepare "phase$p"
        if [[ $p == 3 ]]; then export OPENBLAS_NUM_THREADS=2; fi
        cxx port.cpp -o work/port
        case $p in
            3) ;;
            4) echo 0.7 | work/port > results/basis.txt ;;
            5) python3 -c 'print(*[i/40 for i in range(20,53)])' | work/port > results/basis.txt ;;
            6) python3 -c '[print(c,i/40) for c in (-1,0,1) for i in range(20,53)]' | work/port > results/basis.txt ;;
            *) python3 -c 'from simulate import spins,omega; [print(c,w) for c in spins for w in omega]' | work/port > results/basis.txt ;;
        esac
        if [[ $mode == --full ]]; then
            hip hipcc --offload-arch=gfx1200 -std=c++17 -O3 -ffp-contract=off flow.hip -o work/flow
            if [[ $p == 7 ]]; then cp ../phase6/work/data/*.npz work/data/; fi
            python3 simulate.py
        fi
        if [[ $p == 5 ]]; then
            python3 forecast.py
            sha256sum forecast.py extract.py results/forecast.csv work/data/n32_L68_e8_k{1,-1,3,-3}.npz > forecast.sha256
            if [[ $mode == --full ]]; then python3 simulate.py --outer; fi
        fi
        if [[ $p == 3 ]]; then
            python3 extract.py
            python3 verify.py
        else
            python3 analyze.py
            if [[ -f crosscheck.py ]]; then python3 crosscheck.py; fi
        fi
    ); done
else
    (cd phase9 && python3 analyze.py)
fi
python3 - "$src" <<'PY'
from pathlib import Path
import sys,numpy as np
for f in ["phase1-2/results/radial.csv","phase8/results/born.csv",
          "phase8/results/overlap.csv","phase9/results/amplitudes.csv"]:
    def load(p): return np.loadtxt(p,skiprows=1,delimiter=',')
    np.testing.assert_allclose(load(f),load(Path(sys.argv[1])/f),rtol=1e-8,atol=1e-10)
    print("Radial replay matches",f)
PY
echo "Replay finished in $root"
