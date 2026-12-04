"""family_enc.py DXC [e1 e2 e3 e4]: tries the HelixSR 1.8.1 family scheduler (Apache 2.0, used unchanged) on the
conv3x3 encoder kernels, which 1.8.1 has no recipe for: fragment tables from a synthetic launch (tools/family_tables.py),
then lib/family_hlsl.py, then DXC. Output: build/kernels/<e>_fam, build/cso/px_<e>_fam.cso."""
import json
import os
import runpy
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HELIXSR_PTX_DIR", str(ROOT / "build" / "ptx"))
os.environ.setdefault("HELIXSR_PTX_SM", "89")
os.environ["HELIXSR_FAMILY_TABLES"] = str(ROOT / "build" / "tables")
import netplan  # noqa: E402

LIB = netplan.LIB
sys.path.insert(0, str(LIB))
import family_tables  # noqa: E402
import trace_tables  # noqa: E402

N = "dltss_nchw8_"
ENC = {
    "e1": (256, N + "conv_3x3_pool_conv_1x1_pool_512_032_008_fp16_e5m3_kernel"),
    "e2": (128, N + "conv_3x3_pool_128_064_008_e5m3_fp16_kernel"),
    "e3": (128, N + "conv_3x3_pool_128_064_008_fp16_fp16_kernel"),
    "e4": (128, N + "conv_3x3_pool_064_064_008_fp16_fp16_kernel"),
}


def register(name):
    """Adds the encoder to the 1.8.1 kernel table (in memory only)."""
    import kernels
    block, entry = ENC[name]
    ptx = str(ROOT / "build" / "ptx" / (entry + ".sm_89.ptx"))
    kernels.K[name] = dict(block=(block, 1, 1), two="", installed="pk", cap=entry, ptx=ptx)
    kernels.ENTRY[name] = entry
    return kernels


def tables(name):
    kernels = register(name)
    t = trace_tables.tracer(name)          # reloads ptxsim / kernels from lib
    kk = name.upper()
    t.V.NAMES[kk] = {"ptx": kernels.K[name]["ptx"], "kernel": ENC[name][1]}
    real = t.json

    def load(f):
        d = real.load(f)
        d.setdefault(kk, "")
        return d
    t.json = types.SimpleNamespace(load=load, dumps=real.dumps, dump=real.dump)
    sys.path.insert(0, str(ROOT / "tools"))
    import refsim                          # encoders use instructions the plain simulator lacks
    t.S.CTA = type("EncCTA", (refsim.CTA,), {})
    family_tables.ENTRY[name] = ENC[name][1]
    tab = t.tables(kk, family_tables.synth(name, Path(tempfile.mkdtemp())))
    (ROOT / "build" / "tables" / (kk + ".json")).write_text(json.dumps(tab, indent=1, default=str) + "\n")
    print(name, "sites", len(tab["sites"]), "chains", len(tab["chains"]), "segments",
          [(s["kind"], s["sites"][0], s["sites"][-1]) for s in tab["segments"]][:6],
          "agree", all(s["iterations_agree"] for s in tab["sites"]), "unstable", tab["unstable"][:3], flush=True)


def generate(name, dxc, opts, suffix="fam"):
    register(name)
    out = ROOT / "build" / "kernels" / ("%s_%s" % (name, suffix))
    argv = sys.argv
    sys.argv = ["family_hlsl.py", name, str(out)] + opts
    try:
        runpy.run_path(str(LIB / "family_hlsl.py"), run_name="__main__")
    finally:
        sys.argv = argv
    cso = ROOT / "build" / "cso" / ("px_%s_%s.cso" % (name, suffix))
    hl = out / (name + ".hlsl")
    t = hl.read_text()
    if "PX_FAST" not in t.split("uint px_rtzero()")[0]:
        t = t.replace("uint px_rtzero()", "#ifdef PX_FAST\nuint px_rtzero() { return 0u; }\n#else\nuint px_rtzero()", 1)
        t = t.replace("PXGRID.w; }", "PXGRID.w; }\n#endif", 1)
        hl.write_text(t)
    p = subprocess.run([dxc, "-T", "cs_6_6", "-E", "main", "-O3", "-HV", "2021", "-enable-16bit-types", "-D", "PX_FAST=1",
                        "-I", str(out), "-I", str(LIB.parent / "kernels" / "rt"), "-Fo", str(cso), str(hl)],
                       capture_output=True, text=True)
    print(name, "dxc", "OK %d bytes" % cso.stat().st_size if p.returncode == 0 else (p.stdout + p.stderr)[-600:], flush=True)


if __name__ == "__main__":
    dxc = sys.argv[1]
    names = sys.argv[2:] or ["e4", "e3", "e2", "e1"]
    if os.environ.get("FAM_VARIANTS"):   # tables already traced: only try scheduler options (suffix:opt+opt;...)
        for n in names:
            for v in os.environ["FAM_VARIANTS"].split(";"):
                suf, _, opts = v.partition(":")
                generate(n, dxc, [o for o in opts.split("+") if o], suf)
        sys.exit(0)
    for n in names:
        try:
            tables(n)
            generate(n, dxc, ["--roll", "--half-unpack", "--lds-row8"])
        except BaseException as e:   # noqa: BLE001
            import traceback
            print(n, "FAILED:", type(e).__name__, str(e)[:300])
            traceback.print_exc(limit=3)
