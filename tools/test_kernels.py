"""test_kernels.py --cpu-only | --gpu [--only k11,e4,...]

Runs network kernels with random input. The reference is NVIDIA's original PTX on the CPU (ptxsim) for some groups of a
dispatch. --cpu-only checks the setup and the simulator without touching the graphics card. --gpu needs OBS and the game
closed: a GPU hang would reset the driver.
"""
import argparse
import math
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import netplan

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(netplan.LIB))
import ptxsim  # noqa: E402
import refsim  # noqa: E402

N = "dltss_nchw8_"
TESTS = {   # name: (kernel directory of the first cso, cso files (or (directory, cso) pairs), entry, occurrence)
    "k11": ("k11_gen", ["px_k11_gen", ("k11", "px_k11")], N + "conv_1x1_064_032_032_fp16_fp16_kernel", 0),
    "k4": ("k4_gen", ["px_k4_gen", ("k4", "px_k4")], N + "bilinear_upsample_conv_1x1_conv_1x1_128_064_064_032_064_e5m3_e5m3_kernel", 0),
    "k9": ("k9_gen", ["px_k9_gen", ("k9", "px_k9")], N + "bilinear_upsample_conv_1x1_conv_1x1_128_128_032_064_128_fp16_e5m3_kernel", 0),
    "k10": ("k10_gen", ["px_k10_gen", ("k10", "px_k10")], N + "bilinear_upsample_conv_1x1_conv_1x1_064_128_032_128_064_fp16_fp16_kernel", 0),
    "k7": ("k7_gen", ["px_k7_gen", ("k7", "px_k7")], N + "bilinear_upsample_conv_1x1_128_128_032_fp16_fp16_kernel", 0),
    "e4": ("e4_pk", ["px_e4_pk", ("e4_fam", "px_e4_fam")], N + "conv_3x3_pool_064_064_008_fp16_fp16_kernel", 0),
    "e3": ("e3_pk", ["px_e3_pk", ("e3_fam", "px_e3_fam")], N + "conv_3x3_pool_128_064_008_fp16_fp16_kernel", 0),
    "e2": ("e2_pk", ["px_e2_pk", ("e2_fam", "px_e2_fam"), ("e2_fa", "px_e2_fa"), ("e2_fb", "px_e2_fb"), ("e2_fc", "px_e2_fc"), ("e2_fd", "px_e2_fd")], N + "conv_3x3_pool_128_064_008_e5m3_fp16_kernel", 0),
    "e1": ("e1_pk", ["px_e1_pk", ("e1_fam", "px_e1_fam")], N + "conv_3x3_pool_conv_1x1_pool_512_032_008_fp16_e5m3_kernel", 0),
}


def kcfg(kd, name):
    d = ROOT / "build" / "kernels" / kd
    cfg = (d / (name + "_cfg.h")).read_text()
    slots = [int(v) for v in re.search(r"PX_BUF_PARAMS \{([\d, ]+)\}", cfg).group(1).split(",")]
    pbytes = int(re.search(r"PX_PARAM_BYTES (\d+)", cfg).group(1))
    split = "PXSK" in (d / (name + ".hlsl")).read_text()
    return slots, pbytes, split


SPLIT_LOOP = {"k7": 384, "k11": 368}   # loop count word of the split-K kernels (HelixSR 1.8.1 splitk_hlsl.py)


def setup(name, P, blob, rng):
    kd, csos, entry, occ = TESTS[name]
    s = netplan.spec(entry, occ, P)
    slots, pbytes, _ = kcfg(kd, name)
    sizes = [b for _, b in netplan.buffers(P)]
    mems = {}
    e5m3_in = entry.endswith(("_e5m3_e5m3_kernel", "_e5m3_fp16_kernel"))
    for b in s["bind"]:
        if b["kind"] == "Weight":
            mems[b["arg"]] = np.frombuffer(blob[b["woff"]:b["woff"] + b["wsize"]], np.uint8).copy()
        elif b["kind"] == "Buffer":
            n = sizes[b["role"]] - b["offset"]
            if "Write" in b["access"]:
                mems[b["arg"]] = np.zeros(n, np.uint8)
            elif e5m3_in:      # unsigned 8-bit floats (5 exponent, 3 mantissa bits): the high byte of a positive fp16 >> 7
                v = np.abs(rng.normal(0, 0.7, n)).astype(np.float16).view(np.uint16)
                mems[b["arg"]] = np.minimum(v >> 7, 0xEF).astype(np.uint8)
            else:
                v = rng.normal(0, 0.7, n // 2).astype(np.float16)
                mems[b["arg"]] = np.frombuffer(v.tobytes(), np.uint8).copy()
    return s, slots, pbytes, mems, csos, entry


def simulate(entry, s, mems, count):
    k = ptxsim.Kernel(str(ROOT / "build" / "ptx" / (entry + ".sm_89.ptx")))
    mem = refsim.MaskMemory()
    args = bytearray(s["args"])
    order = []
    base = 0x7F0000000000
    for arg, d in mems.items():
        mem.add(base, d.copy())
        order.append(arg)
        struct.pack_into("<Q", args, arg, base)
        base += (len(d) + 0xFFFFF) // 0x100000 * 0x100000 + 0x100000
    gx, gy, gz = s["grid"]
    total = math.prod(s["grid"])
    picks = sorted({int(i * (total - 1) / max(1, count - 1)) for i in range(count)})
    for g in picks:
        ct = (g % gx, g // gx % gy, g // (gx * gy))
        refsim.run(k, mem, bytes(args), s["grid"], s["block"], ct)
    return {order[i]: (mem.allocs[i][1], m) for i, m in mem.mask.items()}


def values(raw, mask, e5m3):
    if e5m3:
        return (np.frombuffer(raw, np.uint8)[mask].astype(np.uint16) << 7).view(np.float16).astype(np.float64)
    return np.frombuffer(raw, np.float16)[mask[::2]].astype(np.float64)


def compare(gpu, ref, mask, e5m3):
    a, b = values(gpu, mask, e5m3), values(ref.tobytes(), mask, e5m3)
    ok = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a - b)[ok]
    rms = math.sqrt((b[ok] ** 2).mean()) if ok.any() else 0
    return "values %d, not finite gpu %d ref %d, rms %.4f, max err %.5f, rms err %.6f, rel %.2e" % (
        len(a), (~np.isfinite(a)).sum(), (~np.isfinite(b)).sum(), rms, d.max() if len(d) else -1,
        math.sqrt((d ** 2).mean()) if len(d) else -1, math.sqrt((d ** 2).mean()) / rms if rms else -1)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cpu-only", action="store_true")
    g.add_argument("--gpu", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--allow-obs", action="store_true", help="OBS may stay open (not streaming or recording)")
    ap.add_argument("--warm", type=int, default=0, help="dispatches before timing (clock ramp), then 50 timed")
    a = ap.parse_args()
    P = netplan.Params(1129, 635, 1920, 1080)
    blob = netplan.weight_blob((ROOT / "build" / "weights.bin").read_bytes())
    dev = None
    if a.gpu:
        t = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout.lower()
        busy = [n for n in ("obs64.exe", "cyberpunk2077.exe") if n in t and not (a.allow_obs and n == "obs64.exe")]
        if busy:
            raise SystemExit("close first: " + ", ".join(busy))
        import d3d12
        dev = d3d12.Device(False)
        print(dev.name, dev.features(), flush=True)
    total = 0.0
    for name in (a.only.split(",") if a.only else TESTS):
        s, slots, pbytes, mems, csos, entry = setup(name, P, blob, np.random.default_rng(7))
        t0 = time.time()
        ref = None
        try:
            ref = simulate(entry, s, mems, a.groups)
            print("%-4s grid %s cpu reference %.1f s: %s" % (
                name, s["grid"], time.time() - t0,
                ", ".join("arg %d: %d bytes" % (k, m.sum()) for k, (_, m) in ref.items())), flush=True)
        except Exception as e:
            print("%-4s cpu reference not available: %s %s" % (name, type(e).__name__, str(e)[:150]), flush=True)
        if not dev:
            continue
        writes = {b["arg"] for b in s["bind"] if "Write" in b["access"]}
        variants = []
        for c in csos:
            kd_c, cso = (c if isinstance(c, tuple) else (TESTS[name][0], c))
            slots, pbytes, split = kcfg(kd_c, name)
            fs = [1]
            if split:
                iters = struct.unpack_from("<I", s["args"], SPLIT_LOOP[name])[0] + 1
                tiles = math.prod(s["grid"])
                fs = [f for f in (1, 2, 4, 8) if iters % f == 0 and tiles * f <= 256]
            for f in fs:
                variants.append((cso, slots, pbytes, split, f))
        for cso, slots, pbytes, split, f in variants:
            args = bytearray(s["args"][:pbytes])
            for i, arg in enumerate(slots):
                struct.pack_into("<Q", args, arg, (i + 1) << 40)
            args += bytes(-len(args) % 16)
            cb = bytes(args) + struct.pack("<4I", *s["grid"], 0) + (struct.pack("<4I", f, 0, 0, 0) if split else b"")
            srv = [mems[x].tobytes() for x in slots if x not in writes]
            ua = [x for x in slots if x in writes]
            sizes = [len(mems[x]) for x in ua] + ([4 << 20] if split else [])
            grid = (s["grid"][0], s["grid"][1], s["grid"][2] * f)
            data = (ROOT / "build" / "cso" / (cso + ".cso")).read_bytes()
            t0 = time.time()
            out, ms1 = dev.run(data, cb, srv, sizes, grid, 1)
            if a.warm:
                dev.run(data, cb, srv, sizes, grid, a.warm)   # bring the card to its game clocks
            _, ms = dev.run(data, cb, srv, sizes, grid, 50 if a.warm else 8)
            label = cso + (" F=%d" % f if split else "")
            print("     %-15s %.3f ms (first %.3f), with compile %.1f s" % (label, ms, ms1, time.time() - t0), flush=True)
            for x, o in zip(ua, out):
                if ref and x in ref:
                    print("       arg %d: %s" % (x, compare(o, *ref[x], entry.endswith("_e5m3_kernel"))), flush=True)


if __name__ == "__main__":
    main()
