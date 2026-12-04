"""calib_i8.py [--allow-obs]: activation statistics for the int8 encoder layers. Runs the fp16 network on the panning
world sequence and on the still test picture (as frame_test.py does), reads back the inputs of e2, e3 and e4 after a few
frames and writes per-input-channel maxima and percentiles to build/gen/i8_calib.json (local, derived from the network:
not for the repository). The int8 kernels quantize each input channel with scale = p / 127."""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

import frame_test as F
import netplan

ROOT = Path(__file__).resolve().parent.parent
N = "dltss_nchw8_"
OUTK = N + "bilinear_upsample_conv_1x1_conv_1x1_aniso_gaussian_dfn_mid_3x3_128_032_032_048_032_e5m3_fp16_kernel"
COUT = {"e2": 128, "e3": 128, "e4": 256}
LAYERS = {   # name: (entry, input is e5m3)
    "e2": (N + "conv_3x3_pool_128_064_008_e5m3_fp16_kernel", True),
    "e3": (N + "conv_3x3_pool_128_064_008_fp16_fp16_kernel", False),
    "e4": (N + "conv_3x3_pool_064_064_008_fp16_fp16_kernel", False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-obs", action="store_true")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--skip", type=int, default=4, help="frames before the statistics start (history warming up)")
    a = ap.parse_args()
    t = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout.lower()
    busy = [n for n in ("obs64.exe", "cyberpunk2077.exe") if n in t and not (a.allow_obs and n == "obs64.exe")]
    if busy:
        raise SystemExit("close first: " + ", ".join(busy))
    P = netplan.Params(1280, 720, 1920, 1080)
    raw = (ROOT / "build" / "weights.bin").read_bytes()
    blob = netplan.weight_blob(raw)
    import d3d12 as D
    dev = D.Device(False)
    world_all = F.srgb_to_lin(np.fromfile(ROOT / "build" / "world.rgb", np.uint8).reshape(1440, 2560, 3)
                              .astype(np.float32) / 255.0)
    still = F.srgb_to_lin(np.fromfile(ROOT / "build" / "frame_gt.rgb", np.uint8).reshape(1080, 1920, 3)
                          .astype(np.float32) / 255.0)
    samples = {k: [] for k in LAYERS}
    info = {}
    for seq, (world, dx, dy) in {"pan": (world_all, 7, 3), "still": (still, 0, 0)}.items():
        fr = F.Frame(dev, P, blob)
        L0 = F.plan(P, 1, OUTK)
        roles = {}
        for k, (entry, _) in LAYERS.items():
            s = [l for l in L0 if l["name"] == entry][0]
            b = [x for x in s["bind"] if x["arg"] == 0][0]
            w = [int.from_bytes(s["args"][o:o + 4], "little") for o in range(0, 112, 4)]
            roles[k] = (b["role"], b["offset"], w[20], w[21], w[23])   # role, offset, H, W, Cin
            info[k] = {"entry": entry, "H": w[20], "W": w[21], "cin": w[23]}
        fr.dump_before = {LAYERS[k][0]: r[0] for k, r in roles.items()}
        depth = np.full((P.Hr, P.Wr), 0.5, np.float32).tobytes()
        sx, sy = P.Wo / P.Wr, P.Ho / P.Hr
        swap = {}
        ri, wi = fr.names.index("MV_HIST_READ"), fr.names.index("MV_HIST_WRITE")
        for n in range(a.frames):
            jx, jy = F.halton(n + 1, 2) - 0.5, F.halton(n + 1, 3) - 0.5
            P.jx, P.jy, P.reset = jx, jy, 1 if n == 0 else 0
            ox, oy = n * dx, n * dy
            xs = (np.arange(P.Wr) + 0.5 + jx) * sx - 0.5 + ox
            ys = (np.arange(P.Hr) + 0.5 + jy) * sy - 0.5 + oy
            lr = F.bilinear(world, xs, ys)
            rgba = np.concatenate([lr, np.ones(lr.shape[:2] + (1,), np.float32)], 2).astype(np.float16)
            mv = np.zeros((1080, 1920, 2), np.float16)
            mv[..., 0], mv[..., 1] = (n > 0) * dx, (n > 0) * dy

            def ups(f, keep, rgba=rgba, n=n, mv=mv):
                f.upload_tex(f.names.index("GAME_COLOR"), rgba.tobytes(), keep)
                f.upload_tex(f.names.index("GAME_MV"), mv.tobytes(), keep)
                if n == 0:
                    f.upload_tex(f.names.index("GAME_DEPTH"), depth, keep)
            fr.run(F.plan(P, n, OUTK), ups, swap)
            P.pjx, P.pjy, P.hasPrev = jx, jy, True
            swap = {} if swap else {ri: wi, wi: ri}
            if n < a.skip:
                continue
            for k, (role, off, H, W, cin) in roles.items():
                rawb = fr.dumped[LAYERS[k][0]][off:]
                if LAYERS[k][1]:
                    v = (np.frombuffer(rawb, np.uint8)[:cin * H * W].astype(np.uint16) << 7).view(np.float16)
                else:
                    v = np.frombuffer(rawb, np.float16)[:cin * H * W]
                v = v.astype(np.float32).reshape(cin // 8, H, W, 8).transpose(0, 3, 1, 2).reshape(cin, -1)
                samples[k].append(v)
        print("%s: %d frames" % (seq, a.frames), flush=True)
    out = {}
    for k, vs in samples.items():
        v = np.concatenate(vs, 1)
        out[k] = dict(info[k], cout=COUT[k], max=v.max(1).tolist(), p9999=np.percentile(v, 99.99, 1).tolist(),
                      p999=np.percentile(v, 99.9, 1).tolist(), mean=v.mean(1).tolist(),
                      negative=float((v < 0).mean()))
        print("%s: %d channels, max %.3f, p99.99 median %.3f, negative values %.4f%%" % (
            k, v.shape[0], v.max(), float(np.median(out[k]["p9999"])), 100 * out[k]["negative"]))
    dst = ROOT / "build" / "gen" / "i8_calib.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out))
    print("written", dst)


if __name__ == "__main__":
    main()
