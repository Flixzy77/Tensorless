"""enc_ref.py [e2 e3 e4 ...]: a numpy model of the NCHW8 conv3x3+pool encoder kernels, checked against NVIDIA's PTX run on
the CPU (ptxsim/refsim, a few thread groups). No graphics card needed. Prints the error of every hypothesis tried."""
import math
import sys

import numpy as np

import netplan
import test_kernels as T

ROOT = netplan.ROOT
ENC = {   # name: entry, input e5m3
    "e2": (T.N + "conv_3x3_pool_128_064_008_e5m3_fp16_kernel", True),
    "e3": (T.N + "conv_3x3_pool_128_064_008_fp16_fp16_kernel", False),
    "e4": (T.N + "conv_3x3_pool_064_064_008_fp16_fp16_kernel", False),
}


def dims(s):
    """(H, W, Cin, Hp, Wp, Cout) from the argument block (words 20.. of the conv3x3 kernels)."""
    w = [int.from_bytes(s["args"][o:o + 4], "little") for o in range(0, len(s["args"]), 4)]
    return w[20], w[21], w[23], w[25], w[26], w[27]


def canon(tab_entry, src):
    blob, size, co, O, I, K, lay = tab_entry
    return src[co // 2:co // 2 + size // 2].view(np.float16).astype(np.float32).reshape(O, K, K, I)


def unpack_in(raw, H, W, C, e5m3):
    if e5m3:
        v = (np.frombuffer(raw, np.uint8)[:C * H * W].astype(np.uint16) << 7).view(np.float16)
    else:
        v = np.frombuffer(raw, np.float16)[:C * H * W]
    return v.astype(np.float32).reshape(C // 8, H, W, 8).transpose(0, 3, 1, 2).reshape(C, H, W)


def pack_out(x):   # [C][H][W] -> NCHW8 fp16 bytes
    C, H, W = x.shape
    return x.reshape(C // 8, 8, H, W).transpose(0, 2, 3, 1).astype(np.float16)


def pack_full(x):   # full-resolution conv output: the four 2x2 quadrants as separate NCHW8 images [dy][dx][C/8][H/2][W/2][8]
    C, H, W = x.shape
    return x.reshape(C // 8, 8, H // 2, 2, W // 2, 2).transpose(3, 5, 0, 2, 4, 1).astype(np.float16)


def model(inp, w, b, act, pool):
    C, H, W = inp.shape
    pad = np.zeros((C, H + 2, W + 2), np.float32)
    pad[:, 1:-1, 1:-1] = inp
    O = w.shape[0]
    out = np.zeros((O, H, W), np.float32)
    for ky in range(3):
        for kx in range(3):
            win = pad[:, ky:ky + H, kx:kx + W].reshape(C, -1)
            out += (w[:, ky, kx, :] @ win).reshape(O, H, W)
    out += b[:, None, None]
    if act == "relu":
        out = np.maximum(out, 0)
    elif act == "lrelu":
        out = np.where(out > 0, out, out * 0.01)
    Ho, Wo = H // 2, W // 2
    q = out[:, :Ho * 2, :Wo * 2].reshape(O, Ho, 2, Wo, 2)
    p = q.max((2, 4)) if pool == "max" else q.mean((2, 4))
    return out, p


def err(got, ref):
    ok = np.isfinite(got) & np.isfinite(ref)
    d = np.abs(got - ref)[ok]
    rms = math.sqrt((ref[ok] ** 2).mean()) if ok.any() else 0
    return math.sqrt((d ** 2).mean()) / rms if rms else -1, d.max() if len(d) else -1, int(ok.sum())


def check(name, groups=3):
    entry, e5m3 = ENC[name]
    P = netplan.Params(1129, 635, 1920, 1080)
    blob = netplan.weight_blob((ROOT / "build" / "weights.bin").read_bytes())
    src = np.frombuffer((ROOT / "build" / "weights.bin").read_bytes(), np.uint16)
    tab = netplan.weights_table()
    s, slots, pbytes, mems, csos, _ = T.setup(name, P, blob, np.random.default_rng(7))
    H, W, Cin, Hp, Wp, Cout = dims(s)
    bind = {b["arg"]: b for b in s["bind"]}
    wt = [t for t in tab if t[0] == bind[8]["woff"]][0]
    bt = [t for t in tab if t[0] == bind[56]["woff"]][0]
    w = canon(wt, src)
    b = src[bt[2] // 2:bt[2] // 2 + bt[1] // 2].view(np.float16).astype(np.float32)
    print("%s: in %dx%dx%d -> conv %d, pooled %dx%d; weights %s bias %d" % (name, Cin, H, W, Cout, Hp, Wp, w.shape, len(b)))
    ref = T.simulate(entry, s, mems, groups)
    inp = unpack_in(mems[0].tobytes(), H, W, Cin, e5m3)
    for act in ("relu",):
        for pool in ("max",):
            full, pooled = model(inp, w, b, act, pool)
            res = []
            for arg, g in ((40, pack_full(full)), (24, pack_out(pooled))):
                raw, mask = ref[arg]
                r = np.frombuffer(raw.tobytes(), np.float16).astype(np.float32)
                g = g.ravel().astype(np.float32)
                m = mask[::2][:len(g)]
                res.append("arg %d rel %.2e max %.4f n %d" % ((arg,) + err(g[m], r[:len(g)][m])))
            print("   act %-5s pool %-3s  %s" % (act, pool, " | ".join(res)), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:] or ["e2"]:
        check(n)
