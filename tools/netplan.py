"""Reads the network plan (model_gen.inc): argument blocks, grids, bindings and buffer sizes for a frame size."""
import math
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "third_party" / "helixsr-setup-1.8.1" / "lib"
INC = (LIB / "model" / "model_gen.inc").read_text(encoding="utf-8")


class Params:
    def __init__(self, Wr, Hr, Wo, Ho):
        self.Wr, self.Hr, self.Wo, self.Ho = Wr, Hr, Wo, Ho
        self.Wp, self.Hp = (Wo + 127) // 128 * 128, (Ho + 127) // 128 * 128
        self.jx = self.jy = self.pjx = self.pjy = 0.0
        self.hasPrev, self.pre, self.reset = False, 1.0, 0


def _cdiv(a, k):
    return (a + k - 1) // k


def _clog2(d):
    r = 0
    while (1 << r) < d:
        r += 1
    return r


def _magic_s(d):
    return max(0, _clog2(d) - 1)


def _magic_m(d):
    return (((1 << (32 + _magic_s(d))) + d - 1) // d) & 0xFFFFFFFF


def _ldim(o, r):
    return max(256, o // 2 if o // 2 <= r else r // 2)


def _env(P):
    lw, lh = _ldim(P.Wo, P.Wr), _ldim(P.Ho, P.Hr)

    def reduce_n(_, k):
        n = lw * lh
        for _i in range(k):
            n = _cdiv(n, 512)
        return n
    f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
    return dict(P=P, cdiv=_cdiv, u32=lambda v: int(v) & 0xFFFFFFFF, u64=int, double=float, f32d=f32,
                fbits=lambda x: struct.unpack("<I", struct.pack("<f", x))[0], magic_s=_magic_s, magic_m=_magic_m,
                luma_w=lambda _: lw, luma_h=lambda _: lh, luma_n=lambda _: lw * lh, reduce_n=reduce_n,
                luma_bytes=lambda _: 4 * max(256, P.Wo // 2) * max(256, P.Ho // 2))


def ev(expr, P):
    e = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)(?:ull|u)\b", r"\1", expr.strip())
    e = re.sub(r"(u64\([^()]*\)) / (\d+)", r"\1 // \2", e)
    m = re.match(r"^(.+?) \? (.+) : (.+)$", e)
    if m:
        e = "(%s) if (%s) else (%s)" % (m.group(2), m.group(1), m.group(3))
    return eval(e, {"__builtins__": {}}, _env(P))


def _block(name):
    i = INC.index("static void %s(" % name)
    return INC[i:INC.index("\n}", i)]


def buffers(P, net="nchw8"):
    i = INC.index("k_buffers_%s[]" % net)
    t = INC[i:INC.index("};\n", INC.index("\n", i)) if False else INC.index("\n};", i)]
    return [(n, ev(e, P)) for n, e in re.findall(r'\{"(\w+)", \[\]\(const Params& P\) -> u64 \{ (?:\(void\)P; )?return (.+?); \}\}', t)]


def weights_table(net="nchw8"):
    i = INC.index("k_weights_%s[]" % net)
    t = INC[i:INC.index("\n};", i)]
    return [tuple(int(v) for v in m) for m in re.findall(r"\{(\d+)u, (\d+)u, (\d+)u, (\d+)u, (\d+)u, (\d+)u, (\d+)u\}", t)]


def weight_blob(canon, net="nchw8"):
    import numpy as np
    tab = weights_table(net)
    out = np.zeros(max(t[0] + t[1] for t in tab) // 2, np.uint16)
    src = np.frombuffer(canon, np.uint16)
    for blob, size, co, O, I, K, lay in tab:
        s = src[co // 2:co // 2 + size // 2]
        if lay in (0, 3):
            d = s
        elif lay == 1:      # OHWI -> [I/8][H][W][O][i8]
            d = s.reshape(O, K, K, I // 8, 8).transpose(3, 1, 2, 0, 4).ravel()
        elif lay == 2:      # OHWI -> [H][W][I/8][O][i8]
            d = s.reshape(O, K, K, I // 8, 8).transpose(1, 2, 3, 0, 4).ravel()
        else:
            raise ValueError(lay)
        out[blob // 2:blob // 2 + size // 2] = d
    return out.tobytes()


def spec(kernel, occurrence, P, net="nchw8"):
    key = "%s_%s_%d" % (net, kernel, occurrence)
    m = re.search(r'\{Net\w+, "%s", %d, (\d+)u, \{(\d+)u, (\d+)u, (\d+)u\}, args_%s,' % (kernel, occurrence, key), INC)
    size, block = int(m.group(1)), tuple(int(m.group(i)) for i in (2, 3, 4))
    tm = re.search(r"k_tmpl_%s\[\d+\] = \{([\d,]+)\}" % key, INC)
    args = bytearray(int(v) for v in tm.group(1).split(","))
    assert len(args) == size
    for off, e in re.findall(r"put32\(a, (\d+), (.+?)\);", _block("args_" + key)):
        struct.pack_into("<I", args, int(off), ev(e, P))
    grid = [1, 1, 1]
    for i, e in re.findall(r"g\[(\d)\] = (.+?);", _block("grid_" + key)):
        grid[int(i)] = ev(e, P)
    i = INC.index("k_bind_%s[]" % key)
    line = INC[i:INC.index("};", INC.index("{", i)) if False else INC.index("\n", i)]
    bind = []
    for m in re.finditer(r"\{(\d+), (Bind\w+), (\d+), Access(\w+), (nullptr|\[\]\(const Params& P\) -> u64 "
                         r"\{ (?:\(void\)P; )?return .+?; \})(?:, (\d+)u, (\d+)u)?\}", line):
        off = 0
        if m.group(5) != "nullptr":
            off = ev(re.search(r"return (.+?); \}", m.group(5)).group(1), P)
        bind.append(dict(arg=int(m.group(1)), kind=m.group(2)[4:], role=int(m.group(3)), access=m.group(4), offset=off,
                         woff=int(m.group(6) or 0), wsize=int(m.group(7) or 0)))
    return dict(args=bytes(args), grid=tuple(grid), block=block, bind=bind)


if __name__ == "__main__":
    P = Params(1129, 635, 1920, 1080)
    print("padded", P.Wp, P.Hp)
    tot = 0
    for n, b in buffers(P):
        tot += b
        print("  %-40s %9d" % (n, b))
    print("buffers total MiB %.1f" % (tot / 2**20))
    for net, name, occ in re.findall(r'\{\s*(NetNCHW8),\s*"(dltss_\w+)",\s*(\d+)', INC):
        s = spec(name, int(occ), P)
        g = s["grid"]
        print("grid %-14s groups=%-6d binds=%d %s#%s" % (g, math.prod(g), len(s["bind"]), name[6:60], occ))
    print("weight blob", len(weight_blob((ROOT / "build" / "weights.bin").read_bytes())))
