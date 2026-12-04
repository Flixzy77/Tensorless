"""my_conv_test.py [--allow-obs] [--only e2,e3,e4] [--warm 200]: the own conv3x3 kernel (src/shaders/conv3x3.hlsl)
against the numpy model of the layer (tools/enc_ref.py, verified against the reference) on the whole output, and its time
next to the kernel the DLL runs now (family translation). Needs the graphics card: the game closed, no stream running."""
import argparse
import math
import os
import struct
import subprocess
import sys

import numpy as np

import netplan
import test_kernels as T
import enc_ref as E

ROOT = netplan.ROOT
DXC = os.environ.get("DXC", "dxc")   # path to dxc.exe (set DXC=...)
CUR = {"e2": ("e2_fam", "px_e2_fam"), "e3": ("e3_fam", "px_e3_fam"), "e4": ("e4_pk", "px_e4_pk")}
TX, TY = 16, 8


def compile_variant(e5m3, cot, extra=()):
    out = ROOT / "build" / "cso" / ("px_my_%s_c%d%s.cso" % ("e5" if e5m3 else "f16", cot, "".join(extra)))
    p = subprocess.run([DXC, "-T", "cs_6_6", "-E", "main", "-O3", "-HV", "2021", "-enable-16bit-types",
                        "-D", "E5M3=%d" % e5m3, "-D", "COT=%d" % cot] + [a for x in extra for a in ("-D", x)] +
                       ["-Fo", str(out), str(ROOT / "src" / "shaders" / "conv3x3.hlsl")], capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(p.stdout + p.stderr)
    return out.read_bytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-obs", action="store_true")
    ap.add_argument("--only", default="e2,e3,e4")
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--cot", default="16,32")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("-D", action="append", default=[])
    ap.add_argument("--warp", action="store_true",help="software D3D12 on the CPU: checks results, times mean nothing")
    a = ap.parse_args()
    if not a.compile_only and not a.warp:
        t = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout.lower()
        busy = [n for n in ("obs64.exe", "cyberpunk2077.exe") if n in t and not (a.allow_obs and n == "obs64.exe")]
        if busy:
            raise SystemExit("close first: " + ", ".join(busy))
    P = netplan.Params(1129, 635, 1920, 1080)
    raw_w = (ROOT / "build" / "weights.bin").read_bytes()
    blob = netplan.weight_blob(raw_w)
    src = np.frombuffer(raw_w, np.uint16)
    tab = netplan.weights_table()
    dev = None
    if not a.compile_only:
        import d3d12
        dev = d3d12.Device(a.warp)
        print(dev.name, dev.features(), flush=True)
        if a.warp:
            a.warm = 0
    for name in a.only.split(","):
        entry, e5m3 = E.ENC[name]
        s, slots, pbytes, mems, _, _ = T.setup(name, P, blob, np.random.default_rng(11))
        H, W, Cin, Hp, Wp, Cout = E.dims(s)
        if "I8" in a.D and not e5m3:   # real inputs are >= 0 (after relu / max pool): the random test input too
            mems[0] = np.abs(mems[0].view(np.float16)).view(mems[0].dtype) if mems[0].dtype != np.uint8 else                 np.frombuffer(np.abs(np.frombuffer(mems[0].tobytes(), np.float16)).tobytes(), np.uint8).copy()
        bind = {b["arg"]: b for b in s["bind"]}
        w = E.canon([t for t in tab if t[0] == bind[8]["woff"]][0], src)
        bt = [t for t in tab if t[0] == bind[56]["woff"]][0]
        b = src[bt[2] // 2:bt[2] // 2 + bt[1] // 2].view(np.float16).astype(np.float32)
        inp = E.unpack_in(mems[0].tobytes(), H, W, Cin, e5m3)
        full, pooled = E.model(inp, w, b, "relu", "max")
        ref_full = E.pack_full(full).ravel().astype(np.float32)
        ref_pool = E.pack_out(pooled).ravel().astype(np.float32)
        print("%s: %dx%d, %d -> %d channels, %.0f M multiply-adds" % (name, W, H, Cin, Cout, H * W * Cin * Cout * 9 / 1e6))
        # argument block: pointer arguments = (slot + 1) << 40, offset 0 (each buffer bound from its own start)
        order = [0, 8, 56, 40, 24]
        args = bytearray(s["args"][:392])
        for i, arg in enumerate(order):
            struct.pack_into("<Q", args, arg, (i + 1) << 40)
        srv = [mems[0].tobytes(), mems[8].tobytes(), mems[56].tobytes()]
        if "I8" in a.D:   # int8 weights region; input scales from this input's own p99.99 per channel
            import i8quant
            sx = i8quant.act_scales(np.percentile(inp.reshape(Cin, -1), 99.99, axis=1))
            srv[1] = i8quant.region(mems[8].tobytes(), Cin, Cout, sx)
        sizes = [len(mems[40]), len(mems[24])]
        variants = [("my c%d" % c, compile_variant(e5m3, c, tuple(a.D)),(math.ceil(W / TX), math.ceil(H / TY), Cout // c))
                    for c in (int(v) for v in a.cot.split(",")) if Cout % c == 0]
        if not dev:
            print("   compiled:", ", ".join(v[0] for v in variants))
            continue
        cb_my = bytes(args) + bytes(-len(args) % 16)
        for label, cso, grid in variants:
            cb = cb_my + struct.pack("<4I", *grid, 0)
            out, _ = dev.run(cso, cb, srv, sizes, grid, 1)
            a.warm and dev.run(cso, cb, srv, sizes, grid, a.warm)
            _, ms = dev.run(cso, cb, srv, sizes, grid, 1 if a.warp else 100)
            gf = np.frombuffer(out[0], np.float16).astype(np.float32)[:len(ref_full)]
            gp = np.frombuffer(out[1], np.float16).astype(np.float32)[:len(ref_pool)]
            print("   %-8s grid %-13s %.3f ms   full: rel %.2e max %.4f | pooled: rel %.2e max %.4f" % (
                (label, str(grid), ms) + E.err(gf, ref_full)[:2] + E.err(gp, ref_pool)[:2]), flush=True)
        # the kernel the DLL runs now, same inputs (its own binding order and grid; needs 32-lane waves: not on WARP)
        if a.warp:
            continue
        kd, cso_name = CUR[name]
        cslots, cp, _ = T.kcfg(kd, name)
        cargs = bytearray(s["args"][:cp])
        for i, arg in enumerate(cslots):
            struct.pack_into("<Q", cargs, arg, (i + 1) << 40)
        cargs += bytes(-len(cargs) % 16)
        cb = bytes(cargs) + struct.pack("<4I", *s["grid"], 0)
        writes = {bb["arg"] for bb in s["bind"] if "Write" in bb["access"]}
        csrv = [mems[x].tobytes() for x in cslots if x not in writes]
        cua = [x for x in cslots if x in writes]
        data = (ROOT / "build" / "cso" / (cso_name + ".cso")).read_bytes()
        out, _ = dev.run(data, cb, csrv, [len(mems[x]) for x in cua], s["grid"], 1)
        a.warm and dev.run(data, cb, csrv, [len(mems[x]) for x in cua], s["grid"], a.warm)
        _, ms = dev.run(data, cb, csrv, [len(mems[x]) for x in cua], s["grid"], 1 if a.warp else 100)
        res = {x: o for x, o in zip(cua, out)}
        gf = np.frombuffer(res[40], np.float16).astype(np.float32)[:len(ref_full)]
        gp = np.frombuffer(res[24], np.float16).astype(np.float32)[:len(ref_pool)]
        print("   %-8s grid %-13s %.3f ms   full: rel %.2e max %.4f | pooled: rel %.2e max %.4f" % (
            (cso_name[3:], str(s["grid"]), ms) + E.err(gf, ref_full)[:2] + E.err(gp, ref_pool)[:2]), flush=True)


if __name__ == "__main__":
    main()
