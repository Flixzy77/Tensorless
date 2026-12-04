"""Translate the four NCHW8 encoder kernels (no recipe in the 1.8.1 scripts) with the generic translator and compile.

try_conv3x3.py DXC_EXE. Every kernel is tried with 'orig' numerics and with packed fp16 chains ('pk').
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETUP = ROOT / "third_party" / "helixsr-setup-1.8.1"
OUT = ROOT / "build"
DXC = sys.argv[1]
KERNELS = {
    "e1": (256, "dltss_nchw8_conv_3x3_pool_conv_1x1_pool_512_032_008_fp16_e5m3_kernel"),
    "e2": (128, "dltss_nchw8_conv_3x3_pool_128_064_008_e5m3_fp16_kernel"),
    "e3": (128, "dltss_nchw8_conv_3x3_pool_128_064_008_fp16_fp16_kernel"),
    "e4": (128, "dltss_nchw8_conv_3x3_pool_064_064_008_fp16_fp16_kernel"),
}
for name, (block, entry) in KERNELS.items():
    if len(sys.argv) > 2 and name not in sys.argv[2:]:
        continue
    for mma in ("orig", "pk"):
        t = time.time()
        d = OUT / "kernels" / ("%s_%s" % (name, mma))
        d.mkdir(parents=True, exist_ok=True)
        cso = OUT / "cso" / ("px_%s_%s.cso" % (name, mma))
        if cso.exists():
            cso.unlink()
        p = subprocess.run([sys.executable, str(SETUP / "lib" / "ptx2hlsl.py"),
                            str(OUT / "ptx" / (entry + ".sm_89.ptx")), str(d), "--name", name,
                            "--block", "%d,1,1" % block, "--two", "none", "--mma", mma, "--fast"],
                           capture_output=True, text=True)
        state, msg = "TRANSLATE FAILED", (p.stdout + p.stderr)[-500:]
        if p.returncode == 0:
            p = subprocess.run([DXC, "-T", "cs_6_6", "-E", "main", "-O3", "-HV", "2021", "-enable-16bit-types",
                                "-D", "PX_FAST=1", "-I", str(d), "-I", str(SETUP / "kernels" / "rt"),
                                "-Fo", str(cso), str(d / (name + ".hlsl"))], capture_output=True, text=True)
            state, msg = "DXC FAILED", (p.stdout + p.stderr)[-500:]
            if p.returncode == 0 and cso.exists():
                state, msg = "OK", "%d bytes" % cso.stat().st_size
        print("%s %-4s %-16s %s (%.0f s)" % (name, mma, state, msg, time.time() - t), flush=True)
