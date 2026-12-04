"""Translate the main-network kernels k4/k7/k9/k10/k11 with the generic translator (no fragment tables), compile.

try_family.py DXC_EXE. Uses the numerics the 1.8.1 kernel table records for each kernel ('installed').
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETUP = ROOT / "third_party" / "helixsr-setup-1.8.1"
OUT = ROOT / "build"
DXC = sys.argv[1]
sys.path.insert(0, str(SETUP / "lib"))
from kernels import ENTRY, K  # noqa: E402


def one(name):
    t = time.time()
    k = K[name]
    d = OUT / "kernels" / (name + "_gen")
    d.mkdir(parents=True, exist_ok=True)
    cso = OUT / "cso" / ("px_%s_gen.cso" % name)
    if cso.exists():
        cso.unlink()
    p = subprocess.run([sys.executable, str(SETUP / "lib" / "ptx2hlsl.py"),
                        str(OUT / "ptx" / (ENTRY[name] + ".sm_89.ptx")), str(d), "--name", name,
                        "--block", ",".join(map(str, k["block"])), "--two", k.get("two") or "none",
                        "--mma", k["installed"], "--fast"], capture_output=True, text=True)
    state, msg = "TRANSLATE FAILED", (p.stdout + p.stderr)[-300:]
    if p.returncode == 0:
        p = subprocess.run([DXC, "-T", "cs_6_6", "-E", "main", "-O3", "-HV", "2021", "-enable-16bit-types",
                            "-D", "PX_FAST=1", "-I", str(d), "-I", str(SETUP / "kernels" / "rt"),
                            "-Fo", str(cso), str(d / (name + ".hlsl"))], capture_output=True, text=True)
        state, msg = "DXC FAILED", (p.stdout + p.stderr)[-300:]
        if p.returncode == 0 and cso.exists():
            state, msg = "OK", "%d bytes" % cso.stat().st_size
    return "%-4s %-5s %-16s %s (%.0f s)" % (name, k["installed"], state, msg, time.time() - t)


with ThreadPoolExecutor(3) as pool:
    for r in pool.map(one, ["k11", "k7", "k10", "k9", "k4"]):
        print(r, flush=True)
