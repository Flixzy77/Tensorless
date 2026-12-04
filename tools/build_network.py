"""build_network.py --dlss NVNGX_DLSS_DLL --dxc DXC_EXE [--out BUILD_DIR] [--jobs N]

Test build of DLSS Model E from the user's own DLL (read only): weights, PTX, HLSL, DXIL (wave32 only, GTX 16).
Kernels that need fragment tables (launch_synth) are reported as skipped. Each kernel is independent.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETUP = ROOT / "third_party" / "helixsr-setup-1.8.1"
LIB = SETUP / "lib"
NEEDS_TABLES = {"k4", "k9", "k10", "k11", "k7", "u5", "u6", "u8", "u9"}
DXC_ARGS = ["-T", "cs_6_6", "-E", "main", "-O3", "-HV", "2021", "-enable-16bit-types", "-D", "PX_FAST=1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dlss", required=True, type=Path)
    ap.add_argument("--dxc", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "build")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", default="", help="comma-separated recipe names")
    a = ap.parse_args()
    out = a.out
    for d in ("ptx", "kernels", "cso"):
        (out / d).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(LIB))

    dll = a.dlss.read_bytes()
    print("DLL sha256", hashlib.sha256(dll).hexdigest(), len(dll), flush=True)

    import extract_weights
    t = time.time()
    off = extract_weights.locate(dll) or extract_weights.locate(dll, 4)
    print("weights: tensors located:", 0 if off is None else len(off), "of", len(extract_weights.FINGERPRINTS))
    try:
        w = extract_weights.extract(dll)
        (out / "weights.bin").write_bytes(w)
        print("weights: OK %d bytes, checksum matches (%.1f s)" % (len(w), time.time() - t), flush=True)
    except SystemExit as e:
        print("weights: FAILED", e, flush=True)

    import extract_ptx
    from kernels import ENTRY
    have = set()
    for entry, sm, text in extract_ptx.modules(dll):
        (out / "ptx" / ("%s.sm_%d.ptx" % (entry, sm))).write_text(text, encoding="utf-8", newline="\n")
        have.add((entry, sm))
    print("ptx: %d modules" % len(have))
    sm = None
    for s in (89, 80):
        miss = [n for n, e in ENTRY.items() if (e, s) not in have]
        print("ptx: sm_%d has %d of %d needed kernels; missing: %s" % (s, len(ENTRY) - len(miss), len(ENTRY), miss))
        if sm is None and not miss:
            sm = s
    use = sm or 89
    print("ptx: using sm_%d" % use, flush=True)

    env = dict(os.environ, HELIXSR_PTX_DIR=str(out / "ptx"), HELIXSR_PTX_SM=str(use),
               HELIXSR_FAMILY_TABLES=str(out / "tables"), PYTHONUTF8="1")
    import regen_kernels
    names = [n for n in regen_kernels.RECIPES if not a.only or n in a.only.split(",")]

    def one(n):
        t0 = time.time()
        if n in NEEDS_TABLES and not (out / "tables" / (n.upper() + ".json")).exists():
            return n, "SKIPPED", "needs fragment tables (tools/family_tables.py)", 0
        if (ENTRY[n], use) not in have:
            return n, "MISSING", "no PTX in this DLL", 0
        kd = out / "kernels" / n
        cso = out / "cso" / ("px_%s.cso" % n)
        if cso.exists():
            cso.unlink()
        p = subprocess.run([sys.executable, str(LIB / "regen_kernels.py"), str(out / "kernels"), "--only", n],
                           env=env, capture_output=True, text=True, cwd=str(out))
        if p.returncode:
            return n, "TRANSLATE FAILED", (p.stdout + p.stderr)[-400:], time.time() - t0
        p = subprocess.run([str(a.dxc)] + DXC_ARGS + ["-I", str(kd), "-I", str(SETUP / "kernels" / "rt"),
                                                      "-Fo", str(cso), str(kd / (n + ".hlsl"))],
                           capture_output=True, text=True, cwd=str(out))
        if p.returncode or not cso.exists():
            return n, "DXC FAILED", (p.stdout + p.stderr)[-400:], time.time() - t0
        return n, "OK", "%d bytes" % cso.stat().st_size, time.time() - t0

    with ThreadPoolExecutor(a.jobs) as pool:
        res = []
        for r in pool.map(one, names):
            res.append(r)
            print("%-22s %-17s %s (%.0f s)" % r, flush=True)
    for state in ("OK", "SKIPPED", "MISSING", "TRANSLATE FAILED", "DXC FAILED"):
        print("%-17s %d" % (state, sum(r[1] == state for r in res)))


if __name__ == "__main__":
    main()
