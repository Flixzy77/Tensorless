# Third-party notices

## HelixSR setup scripts 1.8.1 (Apache License 2.0)

`third_party/helixsr-setup-1.8.1` holds the `setup/lib` and `setup/kernels` sources of HelixSR 1.8.1,
Copyright 2026 lonewolf0622, licensed under the Apache License, Version 2.0
(`third_party/helixsr-setup-1.8.1/LICENSE-APACHE-2.0`).

Source: https://github.com/lonewolf0622/HelixSR/releases/tag/v1.8.1
(`HelixSR-1.8.1.zip`, sha256 `abab32b16acf2536b39663763c355f3cfd35c4876c90297d6b5481bd9ad03a19`).

Changes: the prebuilt `launch_synth` and `launch_synth.exe` binaries are left out. `lib/ptx2hlsl.py` is
modified (`dp2a.lo.u32.u32` and `cp.async` added, marked in the file). Any file changed later must say so in the file.

This project does not include the HelixSR DLL, which is under the HelixSR Freeware License.
This project is not affiliated with or endorsed by HelixSR, NVIDIA or AMD.

## NVIDIA DLSS (not included)

No NVIDIA weights or kernels are part of this project. They are built on the user's own PC from the user's own
`nvngx_dlss.dll`, stay NVIDIA's property and must not be shared. Everything in `build/` is such local output.
