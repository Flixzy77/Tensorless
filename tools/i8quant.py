"""i8quant.py: int8 weights for the own conv3x3 kernel (src/shaders/conv3x3.hlsl -D I8).

Input channel i is quantized in the kernel as q_i = clamp(round(x_i / sx_i), 0, 127) (inputs are >= 0 after relu / max
pool); sx_i = p99.99 of the channel / 127 (tools/calib_i8.py). The scales are folded into the weights, which get one scale
per output channel: W'[o][i] = W[o][i] * sx_i, s_o = max |W'[o]| / 127, q = round(W' / s_o). The kernel computes
y_o = s_o * sum q x_q + bias. Region layout (bytes, little endian), in place of the fp16 weights:
  q weights [Cin/8][9][Cout][8] int8 | s [Cout] fp32 | 1 / sx [Cin] fp32"""
import numpy as np


def act_scales(p9999):
    p = np.maximum(np.asarray(p9999, np.float64), 1e-3)
    return p / 127.0


def region(w_fp16_bytes, cin, cout, sx):
    """w_fp16_bytes: the layer's weights as stored, [Cin/8][3][3][Cout][8] fp16; sx: input channel scales"""
    w = np.frombuffer(w_fp16_bytes, np.float16)[:cin * 9 * cout].astype(np.float64).reshape(cin // 8, 9, cout, 8)
    sxg = np.asarray(sx, np.float64).reshape(cin // 8, 1, 1, 8)
    wp = w * sxg
    s = np.abs(wp).max(axis=(0, 1, 3)) / 127.0
    s = np.where(s > 0, s, 1.0)
    q = np.clip(np.rint(wp / s[None, None, :, None]), -127, 127).astype(np.int8)
    return q.tobytes() + s.astype(np.float32).tobytes() + (1.0 / np.asarray(sx, np.float64)).astype(np.float32).tobytes()


def region_size(cin, cout):
    return cin * 9 * cout + 4 * cout + 4 * cin
