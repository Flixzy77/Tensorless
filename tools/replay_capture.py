"""replay_capture.py CAPTURE_DIR [--variants fp16,i8] [--mv auto|hi|lo]: runs the network offline on frames captured in the
game (menu "Zapisz 16 klatek", Tensorless\\capture\\<time>\\) and writes, for the last frame, a PNG per variant, the game's
own output and difference maps to build/replay/<capture name>/. Variants: fp16 (own kernels, no int8), i8 (int8 e2-e4
with the scales of build/gen/i8_calib.json), i8game (scales calibrated on the captured frames themselves).
The game's frames are HDR: the PNGs show them tone-mapped (x / (1 + x)) the same way for every variant."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import frame_test as F
import netplan

ROOT = Path(__file__).resolve().parent.parent
DXGI = {2: "rgba32f", 10: "rgba16f", 16: "rg32f", 34: "rg16f", 26: "r11g11b10", 24: "rgb10a2", 28: "rgba8", 41: "r32f",
        40: "r32f", 39: "r32f", 19: "r32f_s8", 20: "r32f_s8", 44: "r24_s8", 45: "r24_s8", 46: "r24_s8", 54: "r16f", 55: "r16f",
        53: "r16f", 87: "bgra8", 9: "rgba16f", 15: "rg32f", 33: "rg16f", 1: "rgba32f", 25: "rgb10a2", 27: "rgba8"}


def parse_meta(d):
    frames = []
    for line in (d / "meta.txt").read_text().splitlines():
        t = line.split()
        if t[0] == "frame":
            f = {"idx": int(t[1]), "tex": {}}
            k = 2
            while k < len(t):
                key = t[k]
                vals = []
                k += 1
                while k < len(t) and not t[k][0].isalpha():
                    vals.append(float(t[k]))
                    k += 1
                f[key] = vals
            frames.append(f)
        else:
            name = t[0]
            f = frames[-1]
            f["tex"][name] = {"format": int(t[2]), "copyformat": int(t[4]), "w": int(t[6]), "h": int(t[7]),
                              "rowbytes": int(t[9]), "rows": int(t[11]), "use": (int(t[13]), int(t[14]))}
    return frames


def f11(bits, mbits):
    """unsigned small float (R11G11B10): 5 exponent bits, mbits mantissa bits"""
    e = (bits >> mbits) & 31
    m = bits & ((1 << mbits) - 1)
    v = np.where(e == 0, m / float(1 << mbits) * 2.0 ** -14, (1 + m / float(1 << mbits)) * 2.0 ** (e.astype(np.float32) - 15))
    return v.astype(np.float32)


def decode(d, idx, name, tex):
    raw = np.fromfile(d / ("%02d_%s.bin" % (idx, name)), np.uint8)
    w, h, rb = tex["w"], tex["h"], tex["rowbytes"]
    uw, uh = tex["use"]
    raw = raw[:rb * tex["rows"]].reshape(tex["rows"], rb)
    kind = DXGI.get(tex["format"], DXGI.get(tex["copyformat"]))
    if kind == "rgba16f":
        a = raw[:, :w * 8].copy().view(np.float16).reshape(h, w, 4).astype(np.float32)
    elif kind == "rgba32f":
        a = raw[:, :w * 16].copy().view(np.float32).reshape(h, w, 4)
    elif kind == "rg16f":
        a = raw[:, :w * 4].copy().view(np.float16).reshape(h, w, 2).astype(np.float32)
    elif kind == "rg32f":
        a = raw[:, :w * 8].copy().view(np.float32).reshape(h, w, 2)
    elif kind == "r11g11b10":
        v = raw[:, :w * 4].copy().view(np.uint32).reshape(h, w)
        a = np.stack([f11(v & 0x7FF, 6), f11((v >> 11) & 0x7FF, 6), f11((v >> 22) & 0x3FF, 5)], 2)
    elif kind == "rgb10a2":
        v = raw[:, :w * 4].copy().view(np.uint32).reshape(h, w)
        a = np.stack([(v & 1023) / 1023.0, ((v >> 10) & 1023) / 1023.0, ((v >> 20) & 1023) / 1023.0], 2).astype(np.float32)
    elif kind in ("rgba8", "bgra8"):
        a = raw[:, :w * 4].reshape(h, w, 4).astype(np.float32) / 255.0
        if kind == "bgra8":
            a = a[..., [2, 1, 0, 3]]
    elif kind in ("r32f", "r32f_s8"):
        a = raw[:, :w * 4].copy().view(np.float32).reshape(h, w)
    elif kind == "r24_s8":
        a = (raw[:, :w * 4].copy().view(np.uint32).reshape(h, w) & 0xFFFFFF).astype(np.float32) / 16777215.0
    elif kind == "r16f":
        a = raw[:, :w * 2].copy().view(np.float16).reshape(h, w).astype(np.float32)
    else:
        raise SystemExit("%s: unknown format %d / %d" % (name, tex["format"], tex["copyformat"]))
    return a[:uh, :uw]


def tonemap(x):
    x = np.maximum(np.nan_to_num(x[..., :3], nan=0.0, posinf=1e4), 0)
    return F.lin_to_srgb(x / (1.0 + x))


def black_dots(img):
    """pixels far darker than every one of their 8 neighbours (isolated black dots)"""
    l = tonemap(img).mean(2)
    p = np.pad(l, 1, mode="edge")
    nb = np.stack([p[1 + dy:1 + dy + l.shape[0], 1 + dx:1 + dx + l.shape[1]] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                   if dy or dx])
    return int(((nb.min(0) - l) > 0.15).sum())


def run_variant(d, frames, variant, mvmode, outk, calib=None):
    f0 = frames[0]
    Wr, Hr, Wo, Ho = (int(v) for v in f0["render"] + f0["out"])
    P = netplan.Params(Wr, Hr, Wo, Ho)
    F.OWN.clear(), F.OWN_E1.clear(), F.I8OFF.clear()
    import gen_dll_tables
    F.OWN.update({e: (c, cot) for e, (c, _, cot) in gen_dll_tables.OWN.items()})
    F.OWN_E1.add(gen_dll_tables.OWN_E1[0])
    blob = netplan.weight_blob((ROOT / "build" / "weights.bin").read_bytes())
    if variant.startswith("i8"):
        blob = F.setup_i8(P, blob, calib)
    mvlo = (mvmode == "lo") or (mvmode == "auto" and f0["mvlo"][0] > 0)
    F.MVLO = mvlo
    fr = F.Frame(DEV, P, blob)
    swap = {}
    ri, wi = fr.names.index("MV_HIST_READ"), fr.names.index("MV_HIST_WRITE")
    sx, sy = Wo / Wr, Ho / Hr
    out = None
    for n, f in enumerate(frames):
        jsign = f.get("jsign", [1])[0]
        P.jx, P.jy = f["jitter"][0] * jsign, f["jitter"][1] * jsign
        P.pre = f["pre"][0] if f["pre"][0] > 0 else 1.0
        P.reset = 1 if n == 0 else 0
        color = decode(d, f["idx"], "color", f["tex"]["color"])
        rgba = np.zeros((Hr, Wr, 4), np.float16)
        rgba[:color.shape[0], :color.shape[1], :3] = color[..., :3]
        rgba[..., 3] = 1
        raw = decode(d, f["idx"], "mv", f["tex"]["mv"])[..., :2]
        msign = f.get("mvsign", [1])[0]
        mvp = raw * np.array([f["mvscale"][0], f["mvscale"][1]], np.float32) * msign   # pixels of the mv texture
        disp = f["mvdisplay"][0] > 0
        mv = np.zeros((Ho, Wo, 2), np.float16)
        if mvlo and not disp:
            mv[:mvp.shape[0], :mvp.shape[1]] = mvp
        elif disp:
            mv[:] = mvp[:Ho, :Wo]
        else:   # as prep.hlsl: nearest render pixel, scaled to output pixels
            ys = np.minimum(((np.arange(Ho) + 0.5) * Hr / Ho).astype(int), Hr - 1)
            xs = np.minimum(((np.arange(Wo) + 0.5) * Wr / Wo).astype(int), Wr - 1)
            mv[:] = (mvp[ys][:, xs] * np.array([sx, sy], np.float32))
        depth = None
        if "depth" in f["tex"]:
            dd = decode(d, f["idx"], "depth", f["tex"]["depth"])
            depth = np.zeros((Hr, Wr), np.float32)
            depth[:dd.shape[0], :dd.shape[1]] = dd

        def ups(fr_, keep, rgba=rgba, mv=mv, depth=depth):
            fr_.upload_tex(fr_.names.index("GAME_COLOR"), rgba.tobytes(), keep)
            fr_.upload_tex(fr_.names.index("GAME_MV"), mv.tobytes(), keep)
            if depth is not None:
                fr_.upload_tex(fr_.names.index("GAME_DEPTH"), depth.tobytes(), keep)
        L = F.plan(P, n, outk)
        out, ms = fr.run(L, ups, swap)
        P.pjx, P.pjy, P.hasPrev = P.jx, P.jy, True
        swap = {} if swap else {ri: wi, wi: ri}
        img = out[:Ho, :, :3].astype(np.float32)
        print("  %s frame %2d gpu %.2f ms finite %s max %.2f" % (variant, n, sum(ms), np.isfinite(img).all(),
                                                              float(np.nanmax(img))), flush=True)
    return out[:Ho, :Wo, :3].astype(np.float32), mvlo


def main():
    global D, DEV
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("--variants", default="fp16,i8")
    ap.add_argument("--mv", choices=("auto", "hi", "lo"), default="auto")
    ap.add_argument("--out-kernel", default="mid")
    ap.add_argument("--allow-obs", action="store_true")
    a = ap.parse_args()
    t = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout.lower()
    busy = [n for n in ("obs64.exe", "cyberpunk2077.exe") if n in t and not (a.allow_obs and n == "obs64.exe")]
    if busy:
        raise SystemExit("close first: " + ", ".join(busy))
    import d3d12
    D = d3d12
    DEV = D.Device(False)
    frames = parse_meta(a.capture)
    outk = F.N + {"fast": "bilinear_upsample_conv_1x1_conv_1x1_aniso_gaussian_dfn_fastpath_3x3_128_032_032_048_032_e5m3_fp16_kernel",
                  "mid": "bilinear_upsample_conv_1x1_conv_1x1_aniso_gaussian_dfn_mid_3x3_128_032_032_048_032_e5m3_fp16_kernel",
                  "full": "bilinear_upsample_conv_1x1_conv_1x1_aniso_gaussian_dfn_3x3_256_032_032_048_032_e5m3_fp16_kernel"}[a.out_kernel]
    f0 = frames[0]
    print("capture: %d frames, render %dx%d, out %dx%d, formats %s, mvlo in game %d, int8 in game %d" % (
        len(frames), *f0["render"], *f0["out"], {k: v["format"] for k, v in f0["tex"].items()}, f0["mvlo"][0], f0["int8"][0]))
    dst = ROOT / "build" / "replay" / a.capture.name
    dst.mkdir(parents=True, exist_ok=True)
    last = frames[-1]
    if "out" in last["tex"]:
        game = decode(a.capture, last["idx"], "out", last["tex"]["out"])[..., :3]
        F.save_png(dst / "game_out.png", tonemap(game))
    col = decode(a.capture, last["idx"], "color", last["tex"]["color"])
    F.save_png(dst / "input_color.png", tonemap(col))
    print("input color: max %.2f, p99.9 %.2f, mean %.3f" % (col.max(), np.percentile(col[..., :3], 99.9), col[..., :3].mean()))
    res = {}
    for v in a.variants.split(","):
        calib = None
        if v == "i8game":
            calib = json.loads((ROOT / "build" / "gen" / "i8_calib_game.json").read_text())
        img, mvlo = run_variant(a.capture, frames, v, a.mv, outk, calib)
        res[v] = img
        tag = "%s_mv%s" % (v, "lo" if mvlo else "hi")
        F.save_png(dst / (tag + ".png"), tonemap(img))
        np.save(dst / (tag + ".npy"), img.astype(np.float16))
        dots = black_dots(img)
        print("%s: black dots (much darker than all 8 neighbours): %d" % (tag, dots))
        print("%s: nan %d, inf %d, negative %d, max %.2f" % (tag, int(np.isnan(img).sum()), int(np.isinf(img).sum()),
                                                          int((img < 0).sum()), float(np.nanmax(img))))
    if "fp16" in res:
        ref = tonemap(res["fp16"])
        lum = lambda x: x.mean(2)
        for v, img in res.items():
            if v == "fp16":
                continue
            t = tonemap(img)
            diff = lum(ref) - lum(t)
            dark = int((diff > 0.25).sum())
            print("%s vs fp16: psnr %.2f dB, pixels much darker than fp16: %d, much brighter: %d" % (
                v, F.psnr(t, ref), dark, int((diff < -0.25).sum())))
            heat = np.clip(np.abs(diff)[..., None] * 4, 0, 1) * np.array([1.0, 0.3, 0.1])
            F.save_png(dst / ("diff_%s.png" % v), heat.astype(np.float32))
    print("written", dst)


if __name__ == "__main__":
    main()
