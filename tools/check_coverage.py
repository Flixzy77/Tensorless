"""Compare the kernels the network plan launches with the kernels that can be translated and those built."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "third_party" / "helixsr-setup-1.8.1" / "lib"
sys.path.insert(0, str(LIB))
from kernels import ENTRY  # noqa: E402

byname = {e: n for n, e in ENTRY.items()}
inc = (LIB / "model" / "model_gen.inc").read_text(encoding="utf-8")
seen = {}
for net, name, occ in re.findall(r'\{\s*(Net\w+),\s*"(\w+)",\s*(\d+)', inc):
    seen.setdefault((net, name), []).append(int(occ))
print("specs", sum(map(len, seen.values())))
for (net, name), occ in seen.items():
    n = byname.get(name)
    built = bool(n) and (ROOT / "build" / "cso" / ("px_%s.cso" % n)).exists()
    ptx = [p.stat().st_size for p in (ROOT / "build" / "ptx").glob(name + ".sm_*.ptx")]
    print("%-9s x%d %-8s %-10s ptx=%s %s" % (net, len(occ), n or "-", "BUILT" if built else ("todo" if n else "NO RECIPE"), ptx, name))
