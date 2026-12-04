"""build_dll.py --dxc DXC_EXE: builds the Tensorless test DLL into build/dist (needs deps/llvm-mingw-x, build/cso,
build/weights.bin, build/kernels from build_network.py / family_tables.py / try_conv3x3.py)."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "build" / "gen"
DIST = ROOT / "build" / "dist"
CC = next((ROOT / "deps" / "llvm-mingw-x").glob("*/bin/x86_64-w64-mingw32-clang++.exe"))
FFX = ROOT / "deps" / "ffx-api"
MODEL = ROOT / "third_party" / "helixsr-setup-1.8.1" / "lib" / "model"


def embed(name, data):
    rows = [", ".join("0x%02x" % b for b in data[i:i + 24]) for i in range(0, len(data), 24)]
    return "static const unsigned char %s[%d] = {\n%s\n};\n" % (name, len(data), ",\n".join(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dxc", required=True)
    a = ap.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "tools" / "gen_dll_tables.py")], check=True)
    sys.path.insert(0, str(ROOT / "tools"))
    import gen_dll_tables
    for cso, e5m3, cot in sorted(set(gen_dll_tables.OWN.values())):   # own kernels (src/shaders/conv3x3.hlsl)
        subprocess.run([a.dxc, "-T", "cs_6_6", "-E", "main", "-O3", "-HV", "2021", "-enable-16bit-types",
                        "-D", "E5M3=%d" % e5m3, "-D", "COT=%d" % cot, "-Fo", str(ROOT / "build" / "cso" / (cso + ".cso")),
                        str(ROOT / "src" / "shaders" / "conv3x3.hlsl")], check=True)
    for cso, e5m3, cot in sorted(set(gen_dll_tables.OWN_I8.values())):   # int8 variants (conv3x3.hlsl -D I8)
        subprocess.run([a.dxc, "-T", "cs_6_6", "-E", "main", "-O3", "-HV", "2021", "-enable-16bit-types", "-D", "I8",
                        "-D", "E5M3=%d" % e5m3, "-D", "COT=%d" % cot, "-Fo", str(ROOT / "build" / "cso" / (cso + ".cso")),
                        str(ROOT / "src" / "shaders" / "conv3x3.hlsl")], check=True)
    # own e1 (src/shaders/e1.hlsl): weights in the argument block (WCB), even / odd columns apart in the tile (SPLIT)
    subprocess.run([a.dxc, "-T", "cs_6_6", "-E", "main", "-O3", "-HV", "2021", "-enable-16bit-types", "-D", "WCB", "-D", "SPLIT",
                    "-Fo", str(ROOT / "build" / "cso" / (gen_dll_tables.OWN_E1[1] + ".cso")),
                    str(ROOT / "src" / "shaders" / "e1.hlsl")], check=True)
    out = "#pragma once\n"
    for s, n in (("prep", "kPrepCso"), ("blit", "kBlitCso")):
        cso = GEN / (s + ".cso")
        subprocess.run([a.dxc, "-T", "cs_6_0", "-E", "main", "-O3", "-I", str(GEN), "-Fo", str(cso),
                        str(ROOT / "src" / "shaders" / (s + ".hlsl"))], check=True)
        out += embed(n, cso.read_bytes())
    (GEN / "shaders_gen.h").write_text(out)
    imgui = next((ROOT / "deps" / "imgui-x").iterdir())
    sl_inc = ROOT / "deps" / "streamline" / "include"
    incs = [GEN, MODEL, imgui, imgui / "backends", FFX / "api" / "include", FFX / "upscalers" / "include", sl_inc]
    cflags = [str(CC), "-std=c++20", "-O2", "-municode", "-Wall", "-Wno-unused-function", "-Wno-missing-braces",
              "-Wno-deprecated-declarations", "-DUNICODE", "-D_UNICODE"]
    for i in incs:
        cflags += ["-I", str(i)]
    obj = ROOT / "build" / "obj"
    obj.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor

    def compile_one(src, extra=()):
        o = obj / (src.stem + ".o")
        p = subprocess.run(cflags + list(extra) + ["-c", str(src), "-o", str(o)], capture_output=True, text=True)
        if p.returncode:
            raise SystemExit("compile failed: %s\n%s" % (src.name, (p.stdout + p.stderr)[-3000:]))
        if p.stderr.strip():
            print(src.name, p.stderr[-2000:])
        return o
    shared = [ROOT / "src" / f for f in ("runner.cpp", "common.cpp", "ui.cpp", "overlay.cpp", "cl_state.cpp")] + [MODEL / "model.cpp"]
    imgui_src = [imgui / f for f in ("imgui.cpp", "imgui_draw.cpp", "imgui_tables.cpp", "imgui_widgets.cpp")]
    imgui_src.append(imgui / "backends" / "imgui_impl_dx12.cpp")
    proxies = ["dxgi.dll", "winhttp.dll", "version.dll", "winmm.dll"]
    import gen_proxy
    for n in proxies:
        gen_proxy.generate(n)
    with ThreadPoolExecutor(8) as pool:
        common_objs = list(pool.map(compile_one, shared + imgui_src[:-1]))
        common_objs.append(compile_one(imgui_src[-1], ["-DCreateDXGIFactory1=tl_CreateDXGIFactory1"]))
        fsr_obj = pool.submit(compile_one, ROOT / "src" / "main.cpp").result()
        sl_obj = pool.submit(compile_one, ROOT / "src" / "sl_main.cpp", ["-DTL_PROXY"]).result()
        px_objs = list(pool.map(compile_one, [GEN / ("proxy_%s.cpp" % n[:-4]) for n in proxies]))
    link = [str(CC), "-shared", "-static", "-municode", "-ld3dcompiler_47", "-luser32", "-Wl,--exclude-all-symbols"]

    import re
    csos = sorted(set(re.findall(r'"(px_\w+\.cso)"', (GEN / "kernels_gen.h").read_text())))

    def data_into(out):
        data = out / "Tensorless"
        (data / "cso").mkdir(parents=True, exist_ok=True)
        for c in csos:
            shutil.copy2(ROOT / "build" / "cso" / c, data / "cso" / c)
        shutil.copy2(ROOT / "build" / "weights.bin", data / "weights.bin")

    def link_one(out_file, objs, extra=()):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = link[:1] + [str(o) for o in objs] + list(extra) + ["-o", str(out_file)] + link[1:]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            raise SystemExit("link failed: %s\n%s" % (out_file.name, (p.stdout + p.stderr)[-3000:]))
        print("built", out_file.relative_to(DIST), out_file.stat().st_size, "bytes", flush=True)

    link_one(DIST / "FSR-slot" / "amd_fidelityfx_upscaler_dx12.dll", common_objs + [fsr_obj])
    data_into(DIST / "FSR-slot")
    # DLSS slot: one build per file name (the installer picks a free one, like HelixSR's file-name choice)
    for n, po in zip(proxies, px_objs):
        link_one(DIST / "DLSS-slot" / "proxy" / n, common_objs + [sl_obj, po], [str(GEN / ("proxy_%s.def" % n[:-4]))])
    data_into(DIST / "DLSS-slot")


if __name__ == "__main__":
    main()
