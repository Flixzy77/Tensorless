"""my_e1_test.py [--allow-obs] [--warp]: own e1 kernel (src/shaders/e1.hlsl) against the numpy model of the layer on the
whole output, and its time next to the kernel the DLL runs now (e1_fam)."""
import argparse
import struct
import subprocess

import numpy as np

import netplan
import test_kernels as T
import enc_ref as E
from my_conv_test import DXC

ROOT = netplan.ROOT


def e5(x):
    h = np.maximum(x, 0).astype(np.float16).view(np.uint16).astype(np.uint32)
    return np.minimum((h + 64) >> 7, 0xFF).astype(np.uint8)


def dec(b):
    return (b.astype(np.uint16) << 7).view(np.float16).astype(np.float32)


def quad(t):
    C, h, w = t.shape
    return t.reshape(C // 8, 8, h // 2, 2, w // 2, 2).transpose(3, 5, 0, 2, 4, 1).ravel()


def plain(t):
    C, h, w = t.shape
    return t.reshape(C // 8, 8, h, w).transpose(0, 2, 3, 1).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-obs", action="store_true")
    ap.add_argument("--warp", action="store_true")
    ap.add_argument("-D", action="append", default=[])
    ap.add_argument("--warm", type=int, default=200)
    a = ap.parse_args()
    cso = ROOT / "build" / "cso" / "px_own_e1.cso"
    p = subprocess.run([DXC, "-T", "cs_6_6", "-E", "main", "-O3", "-HV", "2021", "-enable-16bit-types"] + [x for d in a.D for x in ("-D", d)] + ["-Fo", str(cso),
                        str(ROOT / "src" / "shaders" / "e1.hlsl")], capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(p.stdout + p.stderr)
    P = netplan.Params(1129, 635, 1920, 1080)
    raw = (ROOT / "build" / "weights.bin").read_bytes()
    blob = netplan.weight_blob(raw)
    src = np.frombuffer(raw, np.uint16)
    tab = netplan.weights_table()
    s, slots, pbytes, mems, _, _ = T.setup("e1", P, blob, np.random.default_rng(5))
    bind = {b["arg"]: b for b in s["bind"]}

    def wt(arg):
        return [t for t in tab if t[0] == bind[arg]["woff"]][0]

    def bias(arg):
        t = wt(arg)
        return src[t[2] // 2:t[2] // 2 + t[1] // 2].view(np.float16).astype(np.float32)
    H, W = 288, 480
    inp = E.unpack_in(mems[0].tobytes(), H, W, 16, False)
    A, B = E.model(inp, E.canon(wt(8), src), bias(88), "relu", "max")
    B = B.astype(np.float16).astype(np.float32)
    C = np.maximum(np.einsum("oc,chw->ohw", E.canon(wt(40), src)[:, 0, 0, :], B) + bias(176)[:, None, None], 0)
    D = C.reshape(64, H // 4, 2, W // 4, 2).max((2, 4))
    refs = {80: quad(A), 168: quad(C), 160: plain(D)}

    import d3d12
    if not a.warp:
        t = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout.lower()
        busy = [n for n in ("obs64.exe", "cyberpunk2077.exe") if n in t and not (a.allow_obs and n == "obs64.exe")]
        if busy:
            raise SystemExit("close first: " + ", ".join(busy))
    dev = d3d12.Device(a.warp)
    print(dev.name, flush=True)

    def report(label, ms, outs):
        res = []
        for arg, r in refs.items():
            g = np.frombuffer(outs[arg], np.uint8)[:len(r)]
            res.append("arg %d: same bytes %.3f rel %.2e" % (arg, np.mean(g == e5(r)), E.err(dec(g), dec(e5(r)))[0]))
        print("   %-8s %.3f ms   %s" % (label, ms, " | ".join(res)), flush=True)

    # own kernel: t0 input, t1 whole weight blob (offsets), u0 arg 80, u1 role 4 (args 168 at 0, 160 at 2211840)
    args = bytearray(s["args"][:392])
    for arg, slot in ((0, 0), (8, 1), (40, 1), (88, 1), (176, 1), (80, 2), (168, 3), (160, 3)):
        off = bind[arg]["woff"] if bind[arg]["kind"] == "Weight" else bind[arg]["offset"]
        struct.pack_into("<Q", args, arg, ((slot + 1) << 40) | off)
    grid = (W // 16, H // 8, 1)
    cb = bytes(args) + bytes(400 - len(args)) + struct.pack("<4I", *grid, 0)   # PXP[25] then PXGRID
    if any(d.split("=")[0] == "WCB" for d in a.D):   # weights appended to the argument block
        def wbytes(arg, n):
            o = bind[arg]["woff"]
            return bytes(blob[o:o + n]) + bytes(-n % 16)
        cb += wbytes(8, 9216) + wbytes(40, 4096) + wbytes(88, 64) + wbytes(176, 128)
    srv = [mems[0].tobytes(), blob]
    r4 = bind[160]["offset"] + len(mems[160])
    sizes = [len(mems[80]), r4]
    data = cso.read_bytes()
    out, _ = dev.run(data, cb, srv, sizes, grid, 1)
    if not a.warp:
        dev.run(data, cb, srv, sizes, grid, a.warm)
    _, ms = dev.run(data, cb, srv, sizes, grid, 1 if a.warp else 100)
    report("own", ms, {80: out[0], 168: out[1][:len(mems[168])], 160: out[1][bind[160]["offset"]:]})
    if a.warp:
        return
    cslots, cp, _ = T.kcfg("e1_fam", "e1")
    cargs = bytearray(s["args"][:cp])
    for i, arg in enumerate(cslots):
        struct.pack_into("<Q", cargs, arg, (i + 1) << 40)
    cargs += bytes(-len(cargs) % 16)
    cb = bytes(cargs) + struct.pack("<4I", *s["grid"], 0)
    writes = {b["arg"] for b in s["bind"] if "Write" in b["access"]}
    csrv = [mems[x].tobytes() for x in cslots if x not in writes]
    cua = [x for x in cslots if x in writes]
    data = (ROOT / "build" / "cso" / "px_e1_fam.cso").read_bytes()
    sz = [len(mems[x]) for x in cua]
    out, _ = dev.run(data, cb, csrv, sz, s["grid"], 1)
    dev.run(data, cb, csrv, sz, s["grid"], a.warm)
    _, ms = dev.run(data, cb, csrv, sz, s["grid"], 100)
    report("e1_fam", ms, dict(zip(cua, out)))


if __name__ == "__main__":
    main()
