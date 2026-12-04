"""Minimal D3D12 compute runner through ctypes (no packages): one dispatch on buffers, timing, readback."""
import ctypes as C
import struct
import uuid

HR, VP, U32, U64 = C.c_long, C.c_void_p, C.c_uint32, C.c_uint64
d3d12 = C.WinDLL("d3d12")
dxgi = C.WinDLL("dxgi")
k32 = C.WinDLL("kernel32")
k32.CreateEventW.restype = VP
k32.WaitForSingleObject.argtypes = [VP, U32]


def guid(s):
    return (C.c_ubyte * 16).from_buffer_copy(uuid.UUID(s).bytes_le)


class DxError(Exception):
    pass


def call(obj, idx, *args, types=(), res=HR):
    vt = C.cast(obj, C.POINTER(C.POINTER(VP))).contents
    fn = C.WINFUNCTYPE(res, VP, *types)(vt[idx])
    r = fn(obj, *args)
    if res is HR and r < 0:
        raise DxError("call %d failed 0x%08x" % (idx, r & 0xFFFFFFFF))
    return r


def create(obj, idx, args, types, iid):
    out = VP()
    g = guid(iid)
    call(obj, idx, *args, C.byref(g), C.byref(out), types=tuple(types) + (VP, VP))
    return out


IID_DEVICE = "189819f1-1db6-4b57-be54-1821339b85f7"
IID_QUEUE = "0ec870a6-5d7e-4c22-8cfc-5baae07616ed"
IID_ALLOC = "6102dee4-af59-4b09-b999-b44d73f09b24"
IID_LIST = "5b160d0f-ac1b-4185-8ba8-b3ae42a5a455"
IID_FENCE = "0a753dcf-c4d8-4b91-adf6-be5a60d95a76"
IID_RES = "696442be-a72e-4059-bc79-5b5c98040fad"
IID_HEAP = "8efb471d-616c-4f49-90f7-127bb763fa51"
IID_RS = "c54a6b66-72df-4ee8-8be5-a946a1429214"
IID_PSO = "765a30f3-f624-4c6f-a828-ace948622445"
IID_QHEAP = "0d9658ae-ed45-469e-a61d-970ec583cab4"
IID_FACT4 = "1bc6ea02-ef36-464f-bf0c-21ca39e5168a"
IID_ADAPTER1 = "29038f61-3839-4626-91fd-086879011a05"


class Device:
    def __init__(self, warp):
        f = VP()
        g = guid(IID_FACT4)
        if dxgi.CreateDXGIFactory2(U32(0), C.byref(g), C.byref(f)) < 0:
            raise DxError("factory")
        if warp:
            ad = create(f, 27, (), (), IID_ADAPTER1)
        else:
            ad = VP()
            call(f, 12, 0, C.byref(ad), types=(U32, VP))
        desc = (C.c_ubyte * 400)()
        call(ad, 10, desc, types=(VP,))   # IDXGIAdapter1::GetDesc1
        raw = bytes(desc)
        self.name = raw[:256].decode("utf-16le").split("\0")[0]
        self.vendor = struct.unpack_from("<I", raw, 256)[0]
        if not warp and self.vendor != 0x10DE:
            raise DxError("adapter 0 is not NVIDIA: " + self.name)
        dev = VP()
        g = guid(IID_DEVICE)
        hr = d3d12.D3D12CreateDevice(ad, U32(0xB000), C.byref(g), C.byref(dev))
        if hr < 0:
            raise DxError("device 0x%08x" % (hr & 0xFFFFFFFF))
        self.d = dev
        self.queue = create(dev, 8, ((U32 * 4)(0, 0, 0, 0),), (VP,), IID_QUEUE)
        self.alloc = create(dev, 9, (0,), (U32,), IID_ALLOC)
        self.list = create(dev, 12, (0, 0, self.alloc, None), (U32, U32, VP, VP), IID_LIST)
        call(self.list, 9)
        self.fence = create(dev, 36, (0, 0), (U64, U32), IID_FENCE)
        self.fv = 0
        self.event = k32.CreateEventW(None, 0, 0, None)
        self.keep = []

    def features(self):
        sm = U32(0x67)
        hr = None
        for v in (0x69, 0x68, 0x67, 0x66, 0x65):
            sm.value = v
            try:
                call(self.d, 13, 7, C.byref(sm), 4, types=(U32, VP, U32))
                break
            except DxError as e:
                hr = e
        o1 = (U32 * 6)()
        call(self.d, 13, 8, o1, 24, types=(U32, VP, U32))       # OPTIONS1: WaveOps, min, max, total lanes
        o4 = (U32 * 3)()
        call(self.d, 13, 23, o4, 12, types=(U32, VP, U32))      # OPTIONS4: native 16-bit
        return dict(shader_model=hex(sm.value), wave_ops=o1[0], lanes=(o1[1], o1[2]), native16=o4[2], err=str(hr or ""))

    def buffer(self, size, heap=1, uav=False, state=0):
        size = max(16, (size + 255) // 256 * 256)
        hp = (U32 * 5)(heap, 0, 0, 1, 1)
        rd = struct.pack("<IIQQIHHIIIIII", 1, 0, 0, size, 1, 1, 1, 0, 1, 0, 1, 4 if uav else 0, 0)
        assert len(rd) == 56
        b = C.create_string_buffer(rd, 56)
        return create(self.d, 27, (hp, 0, b, state, None), (VP, U32, VP, U32, VP), IID_RES)

    def va(self, r):
        return call(r, 11, res=U64)

    def write(self, r, data):
        p = VP()
        call(r, 8, 0, None, C.byref(p), types=(U32, VP, VP))
        C.memmove(p, bytes(data), len(data))
        call(r, 9, 0, None, types=(U32, VP), res=None)

    def read(self, r, n):
        p = VP()
        call(r, 8, 0, None, C.byref(p), types=(U32, VP, VP))
        out = C.string_at(p, n)
        call(r, 9, 0, None, types=(U32, VP), res=None)
        return out

    def begin(self):
        call(self.alloc, 8)
        call(self.list, 10, self.alloc, None, types=(VP, VP))

    def submit(self, timeout_ms=20000):
        call(self.list, 9)
        arr = (VP * 1)(self.list)
        call(self.queue, 10, 1, arr, types=(U32, VP), res=None)
        self.fv += 1
        call(self.queue, 14, self.fence, self.fv, types=(VP, U64))
        call(self.fence, 9, self.fv, self.event, types=(U64, VP))
        if k32.WaitForSingleObject(self.event, timeout_ms) != 0:
            raise DxError("timeout waiting for the GPU")
        try:
            call(self.d, 37)
        except DxError as e:
            raise DxError("DEVICE REMOVED: %s" % e)

    def barrier(self, r, a, b):
        x = C.create_string_buffer(struct.pack("<IIQIIII", 0, 0, r.value, 0xFFFFFFFF, a, b, 0), 32)
        call(self.list, 26, 1, x, types=(U32, VP), res=None)

    def pipeline(self, cso):
        self.keep.append(cso)
        b = C.create_string_buffer(cso, len(cso))
        self.keep.append(b)
        rs = create(self.d, 16, (0, b, len(cso)), (U32, VP, C.c_size_t), IID_RS)
        d = C.create_string_buffer(struct.pack("<QQQIIQQII", rs.value, C.addressof(b), len(cso), 0, 0, 0, 0, 0, 0)[:56], 56)
        return rs, create(self.d, 11, (d,), (VP,), IID_PSO)

    def run(self, cso, cb, srvs, uavs, grid, repeat=1):
        """srvs: list of bytes; uavs: list of byte sizes (zero filled). Returns (uav contents, ms per dispatch or None)."""
        rs, pso = self.pipeline(cso)
        up, gpu = [], []
        for s in srvs:
            u = self.buffer(len(s), 2, state=0xAC3)
            self.write(u, s)
            up.append((u, len(s)))
            gpu.append(self.buffer(len(s)))
        uav = [self.buffer(n, uav=True) for n in uavs]
        rb = [self.buffer(n, 3, state=0x400) for n in uavs]
        cbr = self.buffer(len(cb), 2, state=0xAC3)
        self.write(cbr, cb)
        heap = create(self.d, 14, ((U32 * 4)(0, len(srvs) + len(uavs), 1, 0),), (VP,), IID_HEAP)
        cpu, gh = U64(), U64()
        call(heap, 9, C.byref(cpu), types=(VP,), res=VP)
        call(heap, 10, C.byref(gh), types=(VP,), res=VP)
        inc = call(self.d, 15, 0, types=(U32,), res=U32)
        for i, r in enumerate(gpu):
            n = max(16, (len(srvs[i]) + 255) // 256 * 256) // 4
            v = C.create_string_buffer(struct.pack("<IIIIQIIII", 39, 1, 0x1688, 0, 0, n, 0, 1, 0), 40)
            call(self.d, 18, r, v, cpu.value + inc * i, types=(VP, VP, U64), res=None)
        for j, r in enumerate(uav):
            n = max(16, (uavs[j] + 255) // 256 * 256) // 4
            v = C.create_string_buffer(struct.pack("<IIQIIQII", 39, 1, 0, n, 0, 0, 1, 0), 40)
            call(self.d, 19, r, None, v, cpu.value + inc * (len(srvs) + j), types=(VP, VP, VP, U64), res=None)
        qh = create(self.d, 39, ((U32 * 3)(1, 2, 0),), (VP,), IID_QHEAP)
        qrb = self.buffer(16, 3, state=0x400)
        self.begin()
        L = self.list
        for (u, n), g in zip(up, gpu):
            self.barrier(g, 0, 0x400)
            call(L, 15, g, 0, u, 0, n, types=(VP, U64, VP, U64, U64), res=None)
            self.barrier(g, 0x400, 0x40)
        for r in uav:
            self.barrier(r, 0, 0x8)
        call(L, 28, 1, (VP * 1)(heap), types=(U32, VP), res=None)
        call(L, 29, rs, types=(VP,), res=None)
        call(L, 25, pso, types=(VP,), res=None)
        call(L, 37, 0, self.va(cbr), types=(U32, U64), res=None)
        call(L, 31, 1, gh.value, types=(U32, U64), res=None)
        call(L, 31, 2, gh.value + inc * len(srvs), types=(U32, U64), res=None)
        call(L, 53, qh, 2, 0, types=(VP, U32, U32), res=None)
        for _ in range(repeat):
            call(L, 14, *grid, types=(U32, U32, U32), res=None)
            x = C.create_string_buffer(struct.pack("<IIQQQ", 2, 0, 0, 0, 0), 32)
            call(L, 26, 1, x, types=(U32, VP), res=None)
        call(L, 53, qh, 2, 1, types=(VP, U32, U32), res=None)
        call(L, 54, qh, 2, 0, 2, qrb, 0, types=(VP, U32, U32, U32, VP, U64), res=None)
        for r, q, n in zip(uav, rb, uavs):
            self.barrier(r, 0x8, 0x800)
            call(L, 15, q, 0, r, 0, max(16, (n + 255) // 256 * 256), types=(VP, U64, VP, U64, U64), res=None)
        self.submit()
        fr = U64()
        call(self.queue, 16, C.byref(fr), types=(VP,))
        a, b = struct.unpack("<QQ", self.read(qrb, 16))
        out = [self.read(q, n) for q, n in zip(rb, uavs)]
        for r in gpu + uav + rb + [u for u, _ in up] + [cbr, heap, qh, qrb, rs, pso]:
            call(r, 2, res=U32)
        return out, (b - a) * 1000.0 / fr.value / repeat
