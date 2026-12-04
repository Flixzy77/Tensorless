"""make_seq_obj.py: a host-test sequence with a moving object (build/seq_obj): the camera pans over the world picture
as in make_seq.py, and a textured square in front of it moves the other way. Per frame: low-res colour, motion vectors
(R16G16, render pixels, previous - current) and depth (R32, inverted: the square is nearer) at render size; the full-size
picture of the last frame. Where the motion differs at the square's edges, the motion-vector path shows."""
from pathlib import Path

import numpy as np

import frame_test as F

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "seq_obj"
WR, HR, WO, HO = 1129, 635, 1920, 1080
FRAMES, DX, DY = 24, 7, 3                # camera: the background moves left / up on screen
OBJ, VX, VY = 360, -14.0, 5.0            # square side and its screen motion per frame (output pixels)
X0, Y0 = 1300.0, 250.0                   # square's top-left on screen at frame 0

world = F.srgb_to_lin(np.fromfile(ROOT / "build" / "world.rgb", np.uint8).reshape(1440, 2560, 3).astype(np.float32) / 255)
patch = world[1000:1000 + OBJ, 100:100 + OBJ][::-1, ::-1].copy()   # a different texture than the background around it
OUT.mkdir(parents=True, exist_ok=True)
sx, sy = WO / WR, HO / HR


def frame_full(n):
    """the full-size screen image of frame n (with a 2-pixel margin for the bilinear sampling)"""
    ox, oy = n * DX, n * DY
    img = world[oy:oy + HO + 2, ox:ox + WO + 2].copy()
    px, py = X0 + n * VX, Y0 + n * VY
    ix, iy = int(round(px)), int(round(py))
    img[iy:iy + OBJ, ix:ix + OBJ] = patch
    return img, (ix, iy)


meta = ["%d %d %d %d %d %.6f %.6f" % (WR, HR, WO, HO, FRAMES, DX / sx, DY / sy)]
for n in range(FRAMES):
    jx, jy = F.halton(n + 1, 2) - 0.5, F.halton(n + 1, 3) - 0.5
    img, (ix, iy) = frame_full(n)
    xs = (np.arange(WR) + 0.5 - jx) * sx - 0.5
    ys = (np.arange(HR) + 0.5 - jy) * sy - 0.5
    lr = F.bilinear(img, xs, ys)
    rgba = np.concatenate([lr, np.ones(lr.shape[:2] + (1,), np.float32)], 2).astype(np.float16)
    (OUT / ("color_%02d.bin" % n)).write_bytes(rgba.tobytes())
    # motion vectors and depth at the render pixel centres (no jitter, as games give them)
    cx = (np.arange(WR) + 0.5) * sx
    cy = (np.arange(HR) + 0.5) * sy
    inside = ((cx[None, :] >= ix) & (cx[None, :] < ix + OBJ)) & ((cy[:, None] >= iy) & (cy[:, None] < iy + OBJ))
    mv = np.empty((HR, WR, 2), np.float16)
    mv[..., 0] = np.where(inside, -VX / sx, DX / sx)    # previous - current position, render pixels
    mv[..., 1] = np.where(inside, -VY / sy, DY / sy)
    (OUT / ("mv_%02d.bin" % n)).write_bytes(mv.tobytes())
    depth = np.where(inside, 0.8, 0.2).astype(np.float32)
    (OUT / ("depth_%02d.bin" % n)).write_bytes(depth.tobytes())
    meta.append("%.6f %.6f" % (jx, jy))
gt = img[:HO, :WO]
(OUT / "gt_last.bin").write_bytes((F.lin_to_srgb(gt) * 255 + 0.5).astype(np.uint8).tobytes())
(OUT / "obj_last.txt").write_text("%d %d %d\n" % (ix, iy, OBJ))
(OUT / "meta.txt").write_text("\n".join(meta) + "\n")
print("written", OUT, "square at", ix, iy)
