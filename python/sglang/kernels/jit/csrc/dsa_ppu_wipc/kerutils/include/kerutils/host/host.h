/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/
#pragma once

#include <hggc_runtime.h>

#include "kerutils/common/common.h"
#include "kerutils/host/hardware_info.h"

static inline bool is_sm89_or_newer() {
    auto [major, minor] = get_compute_capability(get_current_device());
    return (major > 8) || (major == 8 && minor >= 9);
}
