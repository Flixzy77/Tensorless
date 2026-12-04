"""selftest_warp.py DXC_EXE: checks the D3D12 runner on Windows' software adapter (does not use the graphics card)."""
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

import d3d12

ROOT = Path(__file__).resolve().parent.parent
d = ROOT / "build" / "selftest"
d.mkdir(parents=True, exist_ok=True)
(d / "t.hlsl").write_text("""
cbuffer A : register(b0) { uint4 P[2]; uint4 G; };
ByteAddressBuffer R0 : register(t0);
ByteAddressBuffer R1 : register(t1);
RWByteAddressBuffer W0 : register(u0);
RWByteAddressBuffer W1 : register(u1);
[RootSignature("CBV(b0), DescriptorTable(SRV(t0, numDescriptors = 2)), DescriptorTable(UAV(u0, numDescriptors = 2))")]
[numthreads(64,1,1)]
void main(uint3 i : SV_DispatchThreadID) {
  if (i.x >= 4096) return;
  W0.Store(i.x * 4, R0.Load(i.x * 4) + R1.Load(i.x * 4) * P[1].w);
  W1.Store(i.x * 4, i.x + G.x + G.y * 100 + G.z * 10000);
}
""")
subprocess.run([sys.argv[1], "-T", "cs_6_6", "-E", "main", "-Fo", str(d / "t.cso"), str(d / "t.hlsl")], check=True)
dev = d3d12.Device(True)
a, b = np.arange(4096, dtype=np.uint32), np.arange(4096, dtype=np.uint32)[::-1].copy()
cb = struct.pack("<12I", 0, 0, 0, 0, 0, 0, 0, 7, 64, 2, 3, 0)
for _ in range(3):
    (w0, w1), ms = dev.run((d / "t.cso").read_bytes(), cb, [a.tobytes(), b.tobytes()], [16384, 16384], (64, 1, 1), 2)
print(dev.name, "ok0", bool((np.frombuffer(w0, np.uint32) == a + b * 7).all()),
      "ok1", bool((np.frombuffer(w1, np.uint32) == a + 64 + 200 + 30000).all()), "ms %.3f" % ms)
