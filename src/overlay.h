// Tensorless overlay: Dear ImGui drawn on the swap chain right before Present (after all of the game's
// post-processing), mouse input, performance graphs.
#pragma once
#include "common.h"

namespace gtx::overlay {
// starts a thread that hooks the swap chain (Present / ResizeBuffers) and the command queue; slot: shown in the menu;
// canSwitch: the menu offers the game's original upscaler as an alternative
void install(const char* slot, bool canSwitch);
// after every network evaluate: GPU time and sizes
void report(float gpuMs, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh, const char* mode, bool hdr);
// the network could not start (message shown in the menu)
void report_error(const char* msg);
// a line of diagnostics shown in the menu (e.g. the motion vector units in use)
void report_info(const char* msg);
// frame capture: the number of frames the menu asked for since the last call (0: none); the capture's status line
int take_capture_request();
void report_capture(const char* msg);
}  // namespace gtx::overlay
