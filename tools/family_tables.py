"""family_tables.py [names...]: fragment tables (build/tables/<K>.json) of the fast-1x1 family kernels k4/k7/k9/k10/k11.

HelixSR 1.8.1 (Apache 2.0) traces them with trace_tables.py on a synthetic launch made by its launch_synth tool. This
script builds that launch in Python from the same host model (netplan reads model_gen.inc) instead of running the
prebuilt tool: frame 1, 1920x1080 from 1280x720, every buffer and weight tensor filled with random bytes, as
lib/model/launch_synth.cpp writes it. Then it calls the 1.8.1 tracer unchanged.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HELIXSR_PTX_DIR", str(ROOT / "build" / "ptx"))
os.environ.setdefault("HELIXSR_PTX_SM", "89")
import netplan  # noqa: E402

sys.path.insert(0, str(netplan.LIB))
import trace_tables  # noqa: E402
from kernels import ENTRY  # noqa: E402


def synth(name, work):
    """Port of launch_synth.cpp: one launch capture (manifest.txt, args.bin, alloc-*.bin) with random contents."""
    P = netplan.Params(1280, 720, 1920, 1080)
    entry = ENTRY[name]
    s = netplan.spec(entry, 0, P)
    sizes = [b for _, b in netplan.buffers(P)]
    run = Path(tempfile.mkdtemp(dir=work))
    out = run / "replay" / ("replay-000000-" + entry)
    out.mkdir(parents=True)
    rng = np.random.default_rng(1234)
    args = bytearray(s["args"])
    alloc_of, allocs, ptrs = {}, [], []
    nxt = 0x7F0000000000
    for b in s["bind"]:
        if b["kind"] == "Buffer":
            size, key = sizes[b["role"]], ("B", b["role"])
        elif b["kind"] == "Weight":
            size, key = b["wsize"], ("W", b["woff"])
        else:
            continue
        if key not in alloc_of:
            alloc_of[key] = len(allocs)
            allocs.append((nxt, size))
            nxt += (size + 0xFFFFF) & ~0xFFFFF
        off = b["offset"] if b["kind"] == "Buffer" else 0
        args[b["arg"]:b["arg"] + 8] = (allocs[alloc_of[key]][0] + off).to_bytes(8, "little")
        ptrs.append("pointer %d %d %d" % (b["arg"], alloc_of[key], off))
    g, bl = s["grid"], s["block"]
    lines = ["replay_version 2", "kernel " + entry, "launch %d %d %d %d %d %d 0" % (*g, *bl), "args %d" % len(args)]
    for i, (base, size) in enumerate(allocs):
        lines.append("alloc %d 0x%x %d" % (i, base, size))
        rng.integers(0, 256, size, dtype=np.uint8).tofile(out / ("alloc-%d.bin" % i))
    (out / "manifest.txt").write_text("\n".join(lines + ptrs) + "\n")
    (out / "args.bin").write_bytes(bytes(args))
    (out / "COMPLETE").write_text("")
    return run


def main():
    import json
    names = sys.argv[1:] or ["k11", "k4", "k9", "k10", "k7"]
    od = ROOT / "build" / "tables"
    od.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp())
    for name in names:
        t = trace_tables.tracer(name)
        kk = name.upper()
        t.V.NAMES[kk]["ptx"] = trace_tables.K[name]["ptx"]
        tab = t.tables(kk, synth(name, work))
        (od / (kk + ".json")).write_text(json.dumps(tab, indent=1, default=str) + "\n")
        print(name, "sites", len(tab["sites"]), "chains", len(tab["chains"]),
              "iterations agree", all(s["iterations_agree"] for s in tab["sites"]), "unstable", tab["unstable"][:3],
              flush=True)


if __name__ == "__main__":
    main()
