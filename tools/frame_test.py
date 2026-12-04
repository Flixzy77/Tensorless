"""frame_test.py --gt RAW_RGB24_1920x1080 [--frames 16] [--sign 1|-1] [--allow-obs]

Whole Model E frame on the graphics card: auto exposure, input kernel, all network layers, output kernel, history.
The input is a static 1920x1080 picture rendered at 1129x635 with a sub-pixel jitter per frame (zero motion), so the
output can be compared with the full-size picture. Prints the time of every dispatch and the frame, writes PNGs.
"""
import argparse
import math
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import netplan
import d3d12 as D
from d3d12 import C, U32, U64, VP, call, create

ROOT = Path(__file__).resolve().parent.parent
KD = ROOT / "build" / "kernels"
CSO = ROOT / "build" / "cso"
N = "dltss_nchw8_"
KMAP = {   # kernel name: (kernel directory, config name, cso)
    N + "conv_3x3_pool_conv_1x1_pool_512_032_008_fp16_e5m3_kernel": ("e1_fam", "e1", "px_e1_fam"),
    N + "conv_3x3_pool_128_064_008_e5m3_fp16_kernel": ("e2_pk", "e2", "px_e2_pk"),
    N + "conv_3x3_pool_128_064_008_fp16_fp16_kernel": ("e3_pk", "e3", "px_e3_pk"),
    N + "conv_3x3_pool_064_064_008_fp16_fp16_kernel": ("e4_pk", "e4", "px_e4_pk"),
    # fast-1x1 family kernels (HelixSR 1.8.1 recipes, tables from tools/family_tables.py)
    N + "conv_1x1_064_032_032_fp16_fp16_kernel": ("k11", "k11", "px_k11"),
    N + "bilinear_upsample_conv_1x1_128_128_032_fp16_fp16_kernel": ("k7", "k7", "px_k7"),
    N + "bilinear_upsample_conv_1x1_conv_1x1_064_128_032_128_064_fp16_fp16_kernel": ("k10", "k10", "px_k10"),
    N + "bilinear_upsample_conv_1x1_conv_1x1_128_128_032_064_128_fp16_e5m3_kernel": ("k9", "k9", "px_k9"),
    N + "bilinear_upsample_conv_1x1_conv_1x1_128_064_064_032_064_e5m3_e5m3_kernel": ("k4", "k4", "px_k4"),
    N + "bilinear_upsample_conv_1x1_conv_1x1_aniso_gaussian_dfn_fastpath_3x3_128_032_032_048_032_e5m3_fp16_kernel":
        ("k5f", "k5f", "px_k5f"),
    N + "bilinear_upsample_conv_1x1_conv_1x1_aniso_gaussian_dfn_mid_3x3_128_032_032_048_032_e5m3_fp16_kernel":
        ("k5", "k5", "px_k5"),
    N + "bilinear_upsample_conv_1x1_conv_1x1_aniso_gaussian_dfn_3x3_256_032_032_048_032_e5m3_fp16_kernel":
        ("k5n", "k5n", "px_k5n"),
    "cuda_engine_input_kernel_rel_hdr_mvdiff_mvhi": ("k8_hdr_mvdiff_mvhi", "k8_hdr_mvdiff_mvhi", "px_k8_hdr_mvdiff_mvhi"),
    "cuda_engine_input_kernel_rel_hdr_mvdiff_mvlo": ("k8_hdr_mvdiff_mvlo", "k8_hdr_mvdiff_mvlo", "px_k8_hdr_mvdiff_mvlo"),
}
for _k in ("luma_convert", "reduce_sum", "auto_exposure_copy", "copy_exposure", "clear_buffer"):
    KMAP["cuda_%s_kernel" % _k] = (_k, _k, "px_" + _k)
OWN_E1 = set()   # --own: Tensorless' own e1 (src/shaders/e1.hlsl -D WCB): weights after the grid in the argument block
I8OFF = {}   # --i8: entry -> offset of its int8 weights region in the weight buffer (appended to the blob)
OWN = {}   # --own: Tensorless' own conv3x3 kernels (entry -> (cso, output channels per group)), from gen_dll_tables.OWN
FMT = {"DXGI_FORMAT_R16G16B16A16_FLOAT": (10, 8), "DXGI_FORMAT_R16G16_FLOAT": (34, 4),
       "DXGI_FORMAT_R32_FLOAT": (41, 4), "DXGI_FORMAT_R16_FLOAT": (54, 2)}
SRV_STATE, UAV_STATE, COPY_DST, COPY_SRC = 0x40, 0x8, 0x400, 0x800


def images(P):
    i = netplan.INC.index("k_images_nchw8[]")
    t = netplan.INC[i:netplan.INC.index("\n};", i)]
    out = []
    for name, fmt, size in re.findall(r'\{"(\w+)", (DXGI_FORMAT_\w+), (Size\w+), (?:true|false), (?:true|false)\}', t):
        w, h = {"SizeOne": (1, 1), "SizeRender": (P.Wr, P.Hr), "SizeOutput": (P.Wo, P.Ho),
                "SizeOutputEvenH": (P.Wo, (P.Ho + 1) // 2 * 2)}[size]
        out.append((name, FMT[fmt], w, h))
    return out


def spec(name, occ, P):
    s = netplan.spec(name, occ, P)
    s["args"] = bytearray(s["args"])
    s["name"], s["occ"] = name, occ
    return s


MVLO = False   # --mvlo: render-resolution motion vectors (NVIDIA's mvlo input kernel) instead of display-size ones


def plan(P, n, out_kernel):
    """Port of HelixSR 1.8.1 lib/model/model.cpp plan() (Apache 2.0) for HDR, auto exposure, display-size MVs."""
    L = []
    env = netplan._env(P)
    if n % 2 == 0:
        L.append(spec("cuda_luma_convert_kernel", 0, P))
        k, m = 0, env["luma_n"](P)
        while True:
            k += 1
            m = (m + 511) // 512
            if m <= 1:
                break
        for i in range(k):
            try:
                s = spec("cuda_reduce_sum_kernel", i, P)
            except AttributeError:
                s = spec("cuda_reduce_sum_kernel", 0, P)
            s["grid"] = (env["reduce_n"](P, i + 1), 1, 1)
            struct.pack_into("<I", s["args"], 0, env["reduce_n"](P, i))
            s["bind"] = [dict(arg=8, kind="Buffer", role=1 if i % 2 else 0, access="Read", offset=0, woff=0, wsize=0),
                         dict(arg=16, kind="Buffer", role=0 if i % 2 else 1, access="Write", offset=0, woff=0, wsize=0)]
            L.append(s)
        s = spec("cuda_auto_exposure_copy_kernel", 0, P)
        for b in s["bind"]:
            if b["kind"] == "Buffer":
                b["role"] = 1 if k % 2 else 0
        L.append(s)
    if n == 0:
        L.append(spec("cuda_clear_buffer_kernel", 0, P))
    s = spec("cuda_engine_input_kernel_rel_hdr_mvdiff_mv%s" % ("lo" if MVLO else "hi"), 0, P)
    for off, v in ((108, 1), (184, 1), (336, 0), (340, 0)):
        struct.pack_into("<I", s["args"], off, v)
    L.append(s)
    for name, occ in re.findall(r'\{NetNCHW8, "(dltss_\w+)", (\d+),', netplan.INC):
        if "aniso_gaussian" not in name:
            L.append(spec(name, int(occ), P))
    s = spec(out_kernel, 0, P)
    struct.pack_into("<I", s["args"], 512, 1)
    L.append(s)
    L.append(spec("cuda_copy_exposure_kernel", 0, P))
    return L


class Frame:
    def __init__(self, dev, P, blob):
        self.dev, self.P, self.blob = dev, P, blob
        self.state = {}
        self.bufs = [dev.buffer(b, uav=True) for _, b in netplan.buffers(P)]
        self.bsize = [b for _, b in netplan.buffers(P)]
        self.wbuf = dev.buffer(len(blob))
        self.wsize = len(blob)
        up = dev.buffer(len(blob), 2, state=0xAC3)
        dev.write(up, blob)
        dev.begin()
        dev.barrier(self.wbuf, 0, COPY_DST)
        call(dev.list, 15, self.wbuf, 0, up, 0, len(blob), types=(VP, U64, VP, U64, U64), res=None)
        dev.barrier(self.wbuf, COPY_DST, SRV_STATE)
        dev.submit()
        self.state[self.wbuf.value] = SRV_STATE
        self.imgs = images(P)
        self.tex = [self.texture(f, w, h) for _, f, w, h in self.imgs]
        self.names = [n for n, _, _, _ in self.imgs]
        self.heap = create(dev.d, 14, ((U32 * 4)(0, 1024, 1, 0),), (VP,), D.IID_HEAP)
        self.cpu, self.gpu = U64(), U64()
        call(self.heap, 9, C.byref(self.cpu), types=(VP,), res=VP)
        call(self.heap, 10, C.byref(self.gpu), types=(VP,), res=VP)
        self.inc = call(dev.d, 15, 0, types=(U32,), res=U32)
        self.cb = dev.buffer(256 * 1024, 2, state=0xAC3)
        self.qh = create(dev.d, 39, ((U32 * 3)(1, 128, 0),), (VP,), D.IID_QHEAP)
        self.qrb = dev.buffer(128 * 8, 3, state=COPY_DST)
        self.pso = {}
        self.cfg = {}
        self.shadow = {}
        self.skbuf = None
        self.copies = 0
        w, h = P.Wo, (P.Ho + 1) // 2 * 2
        self.out_rb = dev.buffer(w * 8 * h, 3, state=COPY_DST)

    def texture(self, fmt, w, h):
        hp = (U32 * 5)(1, 0, 0, 1, 1)
        rd = struct.pack("<IIQQIHHIIIIII", 3, 0, 0, w, h, 1, 1, fmt[0], 1, 0, 0, 4, 0)
        b = C.create_string_buffer(rd, 56)
        return create(self.dev.d, 27, (hp, 0, b, 0, None), (VP, U32, VP, U32, VP), D.IID_RES)

    def to(self, r, st, pending):
        cur = self.state.get(r.value, 0)
        if cur != st:
            pending.append(struct.pack("<IIQIIII", 0, 0, r.value, 0xFFFFFFFF, cur, st, 0))
            self.state[r.value] = st

    def flush(self, pending):
        if pending:
            b = C.create_string_buffer(b"".join(pending), 32 * len(pending))
            call(self.dev.list, 26, len(pending), b, types=(U32, VP), res=None)
            pending.clear()

    @staticmethod
    def loc_tex(r):
        return C.create_string_buffer(struct.pack("<QIIQIIIIII", r.value, 0, 0, 0, 0, 0, 0, 0, 0, 0), 48)

    @staticmethod
    def loc_buf(r, fmt, w, h, pitch):
        return C.create_string_buffer(struct.pack("<QIIQIIIIII", r.value, 1, 0, 0, fmt, w, h, 1, pitch, 0), 48)

    def upload_tex(self, role, data, uploads):
        """data: (h, w*bpp) bytes rows; recorded into the open command list."""
        (fid, bpp), w, h = self.imgs[role][1:]
        pitch = (w * bpp + 255) // 256 * 256
        buf = np.zeros((h, pitch), np.uint8)
        buf[:, :w * bpp] = np.frombuffer(data, np.uint8).reshape(h, w * bpp)
        up = self.dev.buffer(buf.size, 2, state=0xAC3)
        self.dev.write(up, buf.tobytes())
        uploads.append(up)
        pend = []
        self.to(self.tex[role], COPY_DST, pend)
        self.flush(pend)
        d, s = self.loc_tex(self.tex[role]), self.loc_buf(up, fid, w, h, pitch)
        call(self.dev.list, 16, d, 0, 0, 0, s, None, types=(VP, U32, U32, U32, VP, VP), res=None)

    def kernel(self, name):
        if name not in self.cfg and name in OWN_E1:
            b = [{"kind": "buf", "slot": s_, "param": p} for p, s_ in ((0, 0), (8, 1), (80, 2), (168, 3))]
            self.cfg[name] = {"buffers": {str(p): {"slot": s_} for p, s_ in
                                          ((0, 0), (8, 1), (40, 1), (88, 1), (176, 1), (80, 2), (168, 3), (160, 3))},
                              "srv": b[:2], "uav": b[2:], "param_bytes": 400, "split": False, "own_e1": True}
            self.pso[name] = self.dev.pipeline((CSO / "px_own_e1.cso").read_bytes())
        if name not in self.cfg and name in OWN:
            cso, cot = OWN[name]
            b = [{"kind": "buf", "slot": i, "param": p} for i, p in enumerate((0, 8, 56, 40, 24))]
            self.cfg[name] = {"buffers": {str(e["param"]): {"slot": e["slot"]} for e in b}, "srv": b[:3], "uav": b[3:],
                              "param_bytes": 392, "split": False, "own": cot, "i8off": I8OFF.get(name)}
            self.pso[name] = self.dev.pipeline((CSO / (cso + ".cso")).read_bytes())
        if name not in self.cfg:
            import json
            kd, cn, cso = KMAP[name]
            self.cfg[name] = json.loads((KD / kd / (cn + ".json")).read_text())
            # split-K family kernels (k7, k11): one more UAV (partials + tile counters) and the slice count after the
            # grid; run unsplit (F = 1)
            self.cfg[name]["split"] = "PXSK" in (KD / kd / (cn + ".hlsl")).read_text()
            self.pso[name] = self.dev.pipeline((CSO / (cso + ".cso")).read_bytes())
        return self.cfg[name], self.pso[name]

    def run(self, launches, uploads_fn, swap):
        dev, L = self.dev, self.dev.list
        cbs = bytearray(256 * 1024)
        dev.begin()
        keep = []
        uploads_fn(self, keep)
        call(L, 28, 1, (VP * 1)(self.heap), types=(U32, VP), res=None)
        call(L, 53, self.qh, 2, 0, types=(VP, U32, U32), res=None)
        slot, cbo = 0, 0
        cbva = dev.va(self.cb)
        dump_rb = {}
        for qi, s in enumerate(launches):
            if s["name"] in getattr(self, "dump_before", {}):   # copy this launch's input buffer before it runs
                role = self.dump_before[s["name"]]
                n_ = (self.bsize[role] + 255) // 256 * 256
                rb = dev.buffer(n_, 3, state=COPY_DST)
                pend = []
                self.to(self.bufs[role], COPY_SRC, pend)
                self.flush(pend)
                call(L, 15, rb, 0, self.bufs[role], 0, n_, types=(VP, U64, VP, U64, U64), res=None)
                dump_rb[s["name"]] = (rb, n_)
            cfg, (rs, pso) = self.kernel(s["name"])
            bind = {b["arg"]: b for b in s["bind"]}

            # a buffer role read (SRV) and written (UAV) by one launch: the reads go to a copy made just before it
            rd = {bind[e["param"]]["role"] for e in cfg["srv"] if e["kind"] == "buf" and bind[e["param"]]["kind"] == "Buffer"}
            wr = {bind[e["param"]]["role"] for e in cfg["uav"] if e["kind"] == "buf"}
            pend = []
            for role in sorted(rd & wr):
                if role not in self.shadow:
                    self.shadow[role] = dev.buffer(self.bsize[role])
                self.to(self.bufs[role], COPY_SRC, pend)
                self.to(self.shadow[role], COPY_DST, pend)
                self.flush(pend)
                n = (self.bsize[role] + 255) // 256 * 256
                call(L, 15, self.shadow[role], 0, self.bufs[role], 0, n, types=(VP, U64, VP, U64, U64), res=None)
                self.copies += 1

            def res_of(param, tex, srv=False, rw=rd & wr):
                b = bind[param]
                if tex:
                    return self.tex[(swap.get(b["role"], b["role"]))], b
                if b["kind"] == "Weight":
                    return self.wbuf, b
                if srv and b["role"] in rw:
                    return self.shadow[b["role"]], b
                return self.bufs[b["role"]], b
            pb = cfg["param_bytes"]
            args = bytearray(s["args"][:pb])
            args += bytes(max(0, pb - len(args)))
            for param, info in cfg["buffers"].items():
                b = bind[int(param)]
                off = b["woff"] if b["kind"] == "Weight" else b["offset"]
                if int(param) == 8 and cfg.get("i8off") is not None:   # int8 kernel: its weights region
                    off = cfg["i8off"]
                struct.pack_into("<Q", args, int(param), ((info["slot"] + 1) << 40) | off)
            args += bytes(-len(args) % 16)
            grid = s["grid"]
            if cfg.get("own"):   # own conv3x3 kernel: 16 x 8 pixel tiles, words 20/21 = H/W, 27 = Cout
                w = struct.unpack_from("<28I", s["args"], 0)
                grid = ((w[21] + 15) // 16, (w[20] + 7) // 8, w[27] // cfg["own"])
            if cfg.get("own_e1"):   # own e1: 16 x 8 pixel tiles, word 24 = W, 25 = H / 2
                w = struct.unpack_from("<26I", s["args"], 0)
                grid = ((w[24] + 15) // 16, (w[25] * 2 + 7) // 8, 1)
            cb = bytes(args) + struct.pack("<4I", *grid, 0)
            if cfg["split"]:
                cb += struct.pack("<4I", 1, 0, 0, 0)
            if cfg.get("own_e1"):
                for arg, n in ((8, 9216), (40, 4096), (88, 64), (176, 128)):
                    o = bind[arg]["woff"]
                    cb += bytes(self.blob[o:o + n])
            cbs[cbo:cbo + len(cb)] = cb
            need = {}
            srv0 = slot
            for e in cfg["srv"]:
                r, b = res_of(e["param"], e["kind"] == "tex", True)
                need.setdefault(r.value, set()).add(SRV_STATE)
                h = self.cpu.value + self.inc * slot
                if e["kind"] == "tex":
                    call(dev.d, 18, r, None, h, types=(VP, VP, U64), res=None)
                else:
                    n = (self.wsize if b["kind"] == "Weight" else self.bsize[b["role"]])
                    n = max(16, (n + 255) // 256 * 256) // 4
                    v = C.create_string_buffer(struct.pack("<IIIIQIIII", 39, 1, 0x1688, 0, 0, n, 0, 1, 0), 40)
                    call(dev.d, 18, r, v, h, types=(VP, VP, U64), res=None)
                self.to(r, SRV_STATE, pend)
                slot += 1
            uav0 = slot
            for e in cfg["uav"]:
                r, b = res_of(e["param"], e["kind"] == "surf")
                need.setdefault(r.value, set()).add(UAV_STATE)
                h = self.cpu.value + self.inc * slot
                if e["kind"] == "surf":
                    call(dev.d, 19, r, None, None, h, types=(VP, VP, VP, U64), res=None)
                else:
                    n = max(16, (self.bsize[b["role"]] + 255) // 256 * 256) // 4
                    v = C.create_string_buffer(struct.pack("<IIQIIQII", 39, 1, 0, n, 0, 0, 1, 0), 40)
                    call(dev.d, 19, r, None, v, h, types=(VP, VP, VP, U64), res=None)
                self.to(r, UAV_STATE, pend)
                slot += 1
            if cfg["split"]:
                if self.skbuf is None:
                    self.skbuf = dev.buffer(4 << 20, uav=True)
                n = (4 << 20) // 4
                v = C.create_string_buffer(struct.pack("<IIQIIQII", 39, 1, 0, n, 0, 0, 1, 0), 40)
                call(dev.d, 19, self.skbuf, None, v, self.cpu.value + self.inc * slot, types=(VP, VP, VP, U64), res=None)
                self.to(self.skbuf, UAV_STATE, pend)
                slot += 1
            both = [k for k, v in need.items() if len(v) > 1]
            if both:
                raise RuntimeError("%s#%d reads and writes one resource" % (s["name"], s["occ"]))
            self.flush(pend)
            call(L, 29, rs, types=(VP,), res=None)
            call(L, 25, pso, types=(VP,), res=None)
            call(L, 37, 0, cbva + cbo, types=(U32, U64), res=None)
            ri = 1
            if cfg["srv"]:
                call(L, 31, ri, self.gpu.value + self.inc * srv0, types=(U32, U64), res=None)
                ri += 1
            if cfg["uav"]:
                call(L, 31, ri, self.gpu.value + self.inc * uav0, types=(U32, U64), res=None)
            call(L, 14, *grid, types=(U32, U32, U32), res=None)
            x = C.create_string_buffer(struct.pack("<IIQQQ", 2, 0, 0, 0, 0), 32)
            call(L, 26, 1, x, types=(U32, VP), res=None)
            call(L, 53, self.qh, 2, qi + 1, types=(VP, U32, U32), res=None)
            cbo += (len(cb) + 255) // 256 * 256
        nq = len(launches) + 1
        call(L, 54, self.qh, 2, 0, nq, self.qrb, 0, types=(VP, U32, U32, U32, VP, U64), res=None)
        o = self.names.index("OUTPUT")
        (fid, bpp), w, h = self.imgs[o][1:]
        pend = []
        self.to(self.tex[o], COPY_SRC, pend)
        self.flush(pend)
        call(L, 16, self.loc_buf(self.out_rb, fid, w, h, w * bpp), 0, 0, 0, self.loc_tex(self.tex[o]), None,
             types=(VP, U32, U32, U32, VP, VP), res=None)
        dev.write(self.cb, bytes(cbs))
        dev.submit(60000)
        self.dumped = {r: dev.read(rb, n_) for r, (rb, n_) in dump_rb.items()}
        for rb, _ in dump_rb.values():
            call(rb, 2, res=U32)
        fr = U64()
        call(dev.queue, 16, C.byref(fr), types=(VP,))
        ts = struct.unpack("<%dQ" % nq, dev.read(self.qrb, nq * 8))
        ms = [(ts[i + 1] - ts[i]) * 1000.0 / fr.value for i in range(nq - 1)]
        out = np.frombuffer(dev.read(self.out_rb, w * bpp * h), np.float16).reshape(h, w, 4)
        for u in keep:
            call(u, 2, res=U32)
        return out, ms


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def bilinear(img, xs, ys):
    h, w = img.shape[:2]
    xs, ys = np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (xs - x0)[None, :, None], (ys - y0)[:, None, None]
    a = img[y0][:, x0] * (1 - fx) + img[y0][:, x1] * fx
    b = img[y1][:, x0] * (1 - fx) + img[y1][:, x1] * fx
    return a * (1 - fy) + b * fy


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def psnr(a, b):
    m = ((a - b) ** 2).mean()
    return 10 * math.log10(1.0 / m) if m > 0 else 99.0


def save_png(path, srgb):
    raw = (np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    h, w = raw.shape[:2]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h),
                    "-i", "-", str(path)], input=raw.tobytes(), check=True)


def setup_i8(P, blob, calib=None):
    """int8 e2-e4: builds the -D I8 kernels, appends their weight regions (scales from build/gen/i8_calib.json or the
    given calibration) to the blob and points OWN / I8OFF at them; returns the new blob"""
    import json
    import i8quant
    from calib_i8 import LAYERS
    if calib is None:
        calib = json.loads((ROOT / "build" / "gen" / "i8_calib.json").read_text())
    dxc = os.environ.get("DXC", "dxc")
    for e5 in (0, 1):
        cso = CSO / ("px_own_i8_%s_c32.cso" % ("e5" if e5 else "f16"))
        subprocess.run([dxc, "-T", "cs_6_6", "-E", "main", "-O3", "-HV", "2021", "-enable-16bit-types", "-D", "I8",
                        "-D", "E5M3=%d" % e5, "-D", "COT=32", "-Fo", str(cso), str(ROOT / "src" / "shaders" / "conv3x3.hlsl")],
                       check=True)
    blob = bytearray(blob)
    for k, (entry, e5) in LAYERS.items():
        s = netplan.spec(entry, 0, P)
        w = [int.from_bytes(s["args"][o:o + 4], "little") for o in range(0, 112, 4)]
        cin, cout = w[23], w[27]
        woff = [x for x in s["bind"] if x["arg"] == 8][0]["woff"]
        reg = i8quant.region(bytes(blob[woff:woff + cin * 9 * cout * 2]), cin, cout, i8quant.act_scales(calib[k]["p9999"]))
        blob += bytes(-len(blob) % 256)
        I8OFF[entry] = len(blob)
        blob += reg
        OWN[entry] = ("px_own_i8_%s_c32" % ("e5" if e5 else "f16"), 32)
    return bytes(blob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--sign", type=float, default=1.0)
    ap.add_argument("--out-kernel", default="fast", help="fast | mid | full")
    ap.add_argument("--render", default="1129x635")
    ap.add_argument("--allow-obs", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--mvlo", action="store_true", help="render-resolution motion vectors (mvlo input kernel)")
    ap.add_argument("--world", type=Path, help="raw rgb24 picture larger than 1920x1080: the camera pans over it")
    ap.add_argument("--world-size", default="2560x1440")
    ap.add_argument("--dx", type=int, default=7)
    ap.add_argument("--dy", type=int, default=3)
    ap.add_argument("--mv", choices=("none", "out", "render"), default="out", help="motion vector units")
    ap.add_argument("--mv-sign", type=float, default=1.0)
    ap.add_argument("--bench", type=int, default=0, help="then run one frame N times back to back and print timings")
    ap.add_argument("--enc", default="", help="encoder variants, e.g. e1=fam,e3=fam (default pk)")
    ap.add_argument("--i8", action="store_true", help="int8 e2-e4 (conv3x3.hlsl -D I8, scales build/gen/i8_calib.json)")
    ap.add_argument("--own", action="store_true", help="own conv3x3 kernels for e2-e4 (src/shaders/conv3x3.hlsl)")
    a = ap.parse_args()
    global MVLO
    MVLO = a.mvlo
    if a.own:
        import gen_dll_tables
        OWN.update({e: (c, cot) for e, (c, _, cot) in gen_dll_tables.OWN.items()})
        if not os.environ.get("NO_OWN_E1"):
            OWN_E1.add(gen_dll_tables.OWN_E1[0])
    for item in filter(None, a.enc.split(",")):
        e, v = item.split("=")
        for k, (kd, cn, cso) in list(KMAP.items()):
            if cn == e:
                KMAP[k] = ("%s_%s" % (e, v), e, "px_%s_%s" % (e, v))
    t = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout.lower()
    busy = [n for n in ("obs64.exe", "cyberpunk2077.exe") if n in t and not (a.allow_obs and n == "obs64.exe")]
    if busy:
        raise SystemExit("close first: " + ", ".join(busy))
    rw, rh = (int(v) for v in a.render.split("x"))
    P = netplan.Params(rw, rh, 1920, 1080)
    outk = N + ("bilinear_upsample_conv_1x1_conv_1x1_aniso_gaussian_dfn_%s_3x3_128_032_032_048_032_e5m3_fp16_kernel"
                % {"fast": "fastpath", "mid": "mid"}.get(a.out_kernel, "x"))
    if a.out_kernel == "full":
        outk = N + "bilinear_upsample_conv_1x1_conv_1x1_aniso_gaussian_dfn_3x3_256_032_032_048_032_e5m3_fp16_kernel"
    if a.world:
        ww, wh = (int(v) for v in a.world_size.split("x"))
        world = srgb_to_lin(np.fromfile(a.world, np.uint8).reshape(wh, ww, 3).astype(np.float32) / 255.0)
        assert (a.frames - 1) * a.dx + 1920 <= ww and (a.frames - 1) * a.dy + 1080 <= wh, "world too small for the pan"
    else:
        world = srgb_to_lin(np.fromfile(a.gt, np.uint8).reshape(1080, 1920, 3).astype(np.float32) / 255.0)
        a.dx = a.dy = 0
    gt = world[:1080, :1920]
    gt_s = lin_to_srgb(gt)
    blob = netplan.weight_blob((ROOT / "build" / "weights.bin").read_bytes())
    if a.i8:   # int8 e2-e4: own kernels with -D I8, their weight regions appended to the blob
        blob = setup_i8(P, blob)
    dev = D.Device(False)
    print(dev.name, flush=True)
    fr = Frame(dev, P, blob)
    depth = np.full((P.Hr, P.Wr), 0.5, np.float32).tobytes()
    sx, sy = P.Wo / P.Wr, P.Ho / P.Hr
    outdir = ROOT / "build" / "frame"
    outdir.mkdir(parents=True, exist_ok=True)
    first_lr = None
    swap = {}
    ri, wi = fr.names.index("MV_HIST_READ"), fr.names.index("MV_HIST_WRITE")
    for n in range(a.frames):
        jx, jy = halton(n + 1, 2) - 0.5, halton(n + 1, 3) - 0.5
        P.jx, P.jy = jx, jy
        P.reset = 1 if n == 0 else 0
        ox, oy = n * a.dx, n * a.dy
        gt = world[oy:oy + 1080, ox:ox + 1920]
        gt_s = lin_to_srgb(gt)
        xs = (np.arange(P.Wr) + 0.5 + a.sign * jx) * sx - 0.5 + ox
        ys = (np.arange(P.Hr) + 0.5 + a.sign * jy) * sy - 0.5 + oy
        lr = bilinear(world, xs, ys)
        first_lr = lr
        rgba = np.concatenate([lr, np.ones(lr.shape[:2] + (1,), np.float32)], 2).astype(np.float16)
        # the camera moved by (dx, dy) output pixels: a point now at x was at x + dx in the previous frame
        k = {"none": 0.0, "out": 1.0, "render": 1.0 / sx}[a.mv] * a.mv_sign * (n > 0)
        mv = np.empty((1080, 1920, 2), np.float16)
        mv[..., 0], mv[..., 1] = k * a.dx, k * a.dy * (sx / sy if a.mv == "render" else 1.0)
        if MVLO:   # render-size motion vectors in render pixels in the top-left of the texture
            mv[:] = 0
            mv[:P.Hr, :P.Wr, 0], mv[:P.Hr, :P.Wr, 1] = k * a.dx / sx, k * a.dy / sy

        def ups(f, keep, rgba=rgba, n=n, mv=mv):
            f.upload_tex(f.names.index("GAME_COLOR"), rgba.tobytes(), keep)
            f.upload_tex(f.names.index("GAME_MV"), mv.tobytes(), keep)
            if n == 0:
                f.upload_tex(f.names.index("GAME_DEPTH"), depth, keep)
        L = plan(P, n, outk)
        t0 = time.time()
        out, ms = fr.run(L, ups, swap)
        P.pjx, P.pjy, P.hasPrev = jx, jy, True
        swap = {} if swap else {ri: wi, wi: ri}
        img = out[:1080, :, :3].astype(np.float32)
        ok = np.isfinite(img).all()
        p = psnr(lin_to_srgb(np.nan_to_num(img)), gt_s)
        print("frame %2d jitter (%+.3f %+.3f) gpu %.2f ms (%d dispatches) psnr %.2f dB finite %s wall %.1f s" % (
            n, jx, jy, sum(ms), len(L), p, ok, time.time() - t0), flush=True)
        if n in (0, 1) or n == a.frames - 1:
            agg = {}
            for s, m in zip(L, ms):
                k = KMAP[s["name"]][1]
                agg[k] = agg.get(k, 0) + m
            print("   " + ", ".join("%s %.2f" % kv for kv in sorted(agg.items(), key=lambda kv: -kv[1])), flush=True)
    if a.bench:
        # the same (odd, no auto exposure) frame back to back, so the card runs at its game clocks
        Lb = plan(P, 1, outk)
        tot, per = [], []
        for _ in range(a.bench):
            _, ms = fr.run(Lb, lambda f, keep: None, swap)
            tot.append(sum(ms))
            per.append(ms)
        best = int(np.argsort(tot)[len(tot) // 2])
        agg = {}
        for s, m in zip(Lb, per[best]):
            k = KMAP[s["name"]][1]
            agg[k] = agg.get(k, 0) + m
        print("bench %d frames: min %.2f ms, median %.2f ms, last 10 avg %.2f ms" % (
            a.bench, min(tot), float(np.median(tot)), float(np.mean(tot[-10:]))))
        print("   median frame: " + ", ".join("%s %.2f" % kv for kv in sorted(agg.items(), key=lambda kv: -kv[1])))
    up = bilinear(first_lr, (np.arange(1920) + 0.5) / sx - 0.5, (np.arange(1080) + 0.5) / sy - 0.5)
    print("bilinear upscale of the last low-res frame: psnr %.2f dB" % psnr(lin_to_srgb(up), gt_s))
    save_png(outdir / ("model_e%s.png" % a.tag), lin_to_srgb(np.nan_to_num(img)))
    save_png(outdir / "bilinear.png", lin_to_srgb(up))
    save_png(outdir / "original.png", gt_s)
    print("written", outdir)


if __name__ == "__main__":
    main()
