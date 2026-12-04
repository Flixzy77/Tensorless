# k5 (dfn_mid output kernel) – what it does

Read from the PTX of `dltss_nchw8_bilinear_upsample_conv_1x1_conv_1x1_aniso_gaussian_dfn_mid_3x3_128_032_032_048_032_e5m3_fp16_kernel`
(720p -> 1080p, the kernel the game uses at scale ratio 1.5–1.7). Work in progress.

## Launch
- Grid 30 x 34 groups of 256 threads; a group covers 64 x 32 display pixels; a thread 2 x 2 display pixels, twice
  (two halves of the code, rows r118 and r118 + 16).
- Network resolution 480 x 288 (display / 4 horizontally, display / 3.75 vertically).

## Network part (cheap: ~0.3 GMAC)
- Same as the decoder layers (tools/dec_ref.py): x = arg0 plain NCHW8 at 144 x 240, 32 ch e5m3; skip = arg8 quadrant
  images at 288 x 480, 32 ch e5m3; z = up2(x) (weights 0.25 / 0.75) + skip.
- y = relu(W1 z + b1), W1 at arg16 (32 x 32 fp16), b1 at arg24.
- p = W2 y + b2, W2 at arg240 (40 x 32), b2 at arg248 (40 values, 10 groups of 4 loaded as ld.global.u32 x 5 per lane
  pair): 40 filter parameters per network pixel, no relu.

## Images
- tex 456 = GAME_COLOR (render size, read with integer loads), surface 464 = ENGINE_COLOR (display size, the
  history warped by the input kernel), tex 472 / 480 = EXPOSURE_CUR (1 x 1, read at 0.5, 0.5; 0 -> 1).
- writes: 488 = OUTPUT, 496 = HIST_COLOR.

## Filter (the expensive part, at display resolution)
1. A 46 x 14 tile of GAME_COLOR texels (644, three loads per thread) goes to shared memory as fp16 x 4. With the HDR
   flag (word 512) each texel is tonemapped: c' = e c; c' *= max(1 / (1 + 0.25 r + 0.5 g + 0.25 b), word 608).
   e = exposure * word 592 * word 600.
2. Display pixel (x, y) -> render position: px = (x + 0.5) * scale_x - 0.5 + jitter (words 528/536, 552/556);
   nearest texel = round-half-away(px), fractional offset d = nearest - px.
3. Parameters (per pixel, from the network parameters at that pixel; fp16 -> fp32):
   - sigma_x, sigma_y = (1.7 sigmoid(p) + 0.17)^2 (times scale^2 unless word 516 == 0);
   - rho = 0.95 * tanh_approx(p) with x(27 + x^2) / (27 + 9 x^2), clamped at |p| > 3;
   - optional widening (word 520 > 0): eigenvalue floor, adds max(0, word520 - 0.5 (sx + sy - sqrt(...))) to both.
4. Gaussian weights over the 3 x 3 nearest texels: w = exp(a dx^2 + b dx dy + c dy^2) with a = -0.5 sy / det,
   b = rho sqrt(sx sy) / det, c = -0.5 sx / det, det = sx sy - rho^2 sx sy; colour = sum w c / sum w.
## Profile on the GTX 1660 Super (4 Dec 2026, 720p -> 1080p, frame_test --bench, translated k5 = 0.95 ms)
- Cut after the first half (network part + first 2 x 2 x 1 rows of pixels written): 0.56 ms, so the second half (tile
  load + filter + history + writes for the other half of the pixels, no network) costs ~0.39 ms and the network part
  ~0.17 ms.
- Prefetching the six GAME_COLOR tile loads at the start of the kernel: no change (0.95 ms) – not latency bound.
- The translation adds no real overhead under PX_FAST (fma stays fused, rounding barriers fold away).
- The filter is ALU bound: ~650 instructions per display pixel (9 taps x exp + 3 x 3 statistics + tanh polynomials +
  history blend). Lower bound for 2.07 M pixels at 1408 lanes x 1.8 GHz is ~0.5 ms with this math, so an own kernel
  can save ~0.2–0.3 ms at most (fp16 for the tap weights), i.e. about 1 % of a 21 ms game frame.

5. Then (not decoded yet): 3 x 3 neighbourhood statistics per pixel (bitmask r2497 from |d| * word 536/540 < 0.5),
   tanh of 5 parameters (word 624), blend factor from sigmoid params (words 584, 588), history ENGINE_COLOR 2 x 2 reads
   (tonemapped the same way), lerp current / history, inverse tonemap, write OUTPUT and HIST_COLOR.
