"""pe_exports.py DLL...: exported function names, imported DLLs and the signature size of PE files (read only)."""
import struct
import sys


def rva2off(secs, rva):
    for va, vs, raw in secs:
        if va <= rva < va + max(vs, 1):
            return rva - va + raw
    return None


def info(path):
    d = open(path, "rb").read()
    pe = struct.unpack_from("<I", d, 0x3C)[0]
    nsec = struct.unpack_from("<H", d, pe + 6)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", d, opt)[0]
    dd = opt + (112 if magic == 0x20B else 96)
    secs = []
    so = opt + struct.unpack_from("<H", d, pe + 20)[0]
    for i in range(nsec):
        vs, va, rs, raw = struct.unpack_from("<IIII", d, so + i * 40 + 8)
        secs.append((va, vs, raw))
    ex_rva = struct.unpack_from("<I", d, dd)[0]
    names = []
    if ex_rva:
        o = rva2off(secs, ex_rva)
        n_names, _, a_names = struct.unpack_from("<III", d, o + 24)[0], 0, struct.unpack_from("<I", d, o + 32)[0]
        no = rva2off(secs, a_names)
        for i in range(n_names):
            s = rva2off(secs, struct.unpack_from("<I", d, no + 4 * i)[0])
            names.append(d[s:d.index(b"\0", s)].decode())
    imp_rva = struct.unpack_from("<I", d, dd + 8)[0]
    imps = []
    if imp_rva:
        o = rva2off(secs, imp_rva)
        while True:
            nm = struct.unpack_from("<I", d, o + 12)[0]
            if not nm:
                break
            s = rva2off(secs, nm)
            imps.append(d[s:d.index(b"\0", s)].decode())
            o += 20
    cert = struct.unpack_from("<II", d, dd + 4 * 8)
    return names, imps, cert[1]


if __name__ == "__main__":
    for p in sys.argv[1:]:
        n, i, c = info(p)
        print("==", p.split("\\")[-1], "signature bytes", c)
        print("  exports:", ", ".join(n) or "-")
        print("  imports:", ", ".join(i))
