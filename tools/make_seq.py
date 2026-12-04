"""make_seq.py: the panning test sequence for the DLL host test (build/seq): low-res RGBA16F frames, jitter, motion,
and the full-size picture of the last frame."""
import struct
from pathlib import Path

import numpy as np

import frame_test as F

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "seq"
WR, HR, WO, HO = 1129, 635, 1920, 1080
FRAMES, DX, DY = 24, 7, 3

world = F.srgb_to_lin(np.fromfile(ROOT / "build" / "world.rgb", np.uint8).reshape(1440, 2560, 3).astype(np.float32) / 255)
OUT.mkdir(parents=True, exist_ok=True)
sx, sy = WO / WR, HO / HR
meta = ["%d %d %d %d %d %.6f %.6f" % (WR, HR, WO, HO, FRAMES, DX / sx, DY / sy)]   # motion in render pixels
for n in range(FRAMES):
    jx, jy = F.halton(n + 1, 2) - 0.5, F.halton(n + 1, 3) - 0.5
    ox, oy = n * DX, n * DY
    xs = (np.arange(WR) + 0.5 - jx) * sx - 0.5 + ox      # sampled at pixel centre - jitter (verified with Model E)
    ys = (np.arange(HR) + 0.5 - jy) * sy - 0.5 + oy
    lr = F.bilinear(world, xs, ys)
    rgba = np.concatenate([lr, np.ones(lr.shape[:2] + (1,), np.float32)], 2).astype(np.float16)
    (OUT / ("color_%02d.bin" % n)).write_bytes(rgba.tobytes())
    meta.append("%.6f %.6f" % (jx, jy))
gt = world[oy:oy + HO, ox:ox + WO]
(OUT / "gt_last.bin").write_bytes((F.lin_to_srgb(gt) * 255 + 0.5).astype(np.uint8).tobytes())
up = F.bilinear(lr, (np.arange(WO) + 0.5) / sx - 0.5, (np.arange(HO) + 0.5) / sy - 0.5)
print("bilinear psnr %.2f" % F.psnr(F.lin_to_srgb(up), F.lin_to_srgb(gt)))
(OUT / "meta.txt").write_text("\n".join(meta) + "\n")
print("written", OUT)
