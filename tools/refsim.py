"""ptxsim (HelixSR 1.8.1, Apache 2.0) extended with the instructions of the encoder kernels (PTX ISA manual)."""
import sys

import numpy as np

import netplan

sys.path.insert(0, str(netplan.LIB))
import ptxsim  # noqa: E402
from ptxsim import f2h, h2f, hi, lo, pack  # noqa: E402


class MaskMemory(ptxsim.Memory):
    """Memory that records which bytes were written."""

    def __init__(self):
        super().__init__()
        self.mask = {}

    def write(self, addr, data):
        super().write(addr, data)
        ai, off = self._loc(addr.astype(np.uint64), data.shape[1])
        for i in set(ai.tolist()):
            m = self.mask.setdefault(i, np.zeros(len(self.allocs[i][1]), bool))
            m[(off[ai == i][:, None] + np.arange(data.shape[1])).ravel()] = True


class CTA(ptxsim.CTA):
    grid = (1, 1, 1)

    def val(self, s, idx, width=32):
        s = s.strip()
        if s.startswith("%nctaid."):
            return np.full(len(idx), self.grid["xyz".index(s[-1])], dtype=np.uint64)
        return super().val(s, idx, width)

    def op_mul(self, op, o, idx):
        if ".hi." in op:
            t = self.typ(op)
            return self.out(o[0], idx, (self.sval(o[1], idx, t) * self.sval(o[2], idx, t)) >> 32, t)
        if op.endswith("f16x2"):
            return self.f16op(o, idx, lambda a, b: a * b)
        return super().op_mul(op, o, idx)

    def op_cvt(self, op, o, idx):
        if op in ("cvt.u16.u32", "cvt.u32.u16"):
            return self.out(o[0], idx, self.val(o[1], idx) & np.uint64(0xFFFF), "b32")
        return super().op_cvt(op, o, idx)

    def op_shl(self, op, o, idx):
        if op == "shl.b16":
            a = self.val(o[1], idx).astype(np.int64)
            n = self.val(o[2], idx).astype(np.int64)
            return self.out(o[0], idx, (a << np.minimum(n, 16)) & 0xFFFF, "b32")
        return super().op_shl(op, o, idx)

    def op_max(self, op, o, idx):
        if op.endswith("f16x2"):
            return self.f16op(o, idx, np.fmax)
        return super().op_max(op, o, idx)

    def op_dp2a(self, op, o, idx):
        assert op == "dp2a.lo.u32.u32", op
        a, b, c = (self.sval(x, idx, "u32") for x in o[1:4])
        self.out(o[0], idx, c + (a & 0xFFFF) * (b & 0xFF) + (a >> 16) * ((b >> 8) & 0xFF), "b32")

    def op_cp(self, op, o, idx):
        if "commit_group" in op or "wait_group" in op:
            return
        n = self.sval(o[3], idx, "u32") if len(o) > 3 else np.full(len(idx), 16)
        data = np.zeros((len(idx), 16), np.uint8)
        sel = n > 0
        assert ((n == 0) | (n == 16)).all()
        if sel.any():
            data[sel] = self.mem.read(self.addr(o[1], idx)[sel], 16)
        self.store("shared", self.addr(o[0], idx), data)


def run(kernel, mem, args, grid, block, ctaid):
    c = CTA(kernel, mem, args, ctaid, block)
    c.grid = grid
    return c.run()
