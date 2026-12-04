#pragma once
#include "runner.h"

namespace gtx {
extern UiState g_ui;
void load_settings();
void save_settings();
// Insert toggles the menu; arrows choose and change. altUpscaler: name of the switchable alternative (null: none).
void poll_keys(bool canSwitch);
Panel make_panel(const Runner* r, const char* slot, const char* altUpscaler);
}  // namespace gtx
