/* SPDX-License-Identifier: MIT */
#ifndef _K74_PRIVATE_ROCKET_PIN_CORE_H
#define _K74_PRIVATE_ROCKET_PIN_CORE_H
#include <linux/ioctl.h>
#include <linux/types.h>

/* Private test ioctl. Only a pristine file may narrow its scheduler list.
 * Ordinary files and the existing 1.1 wire protocol are unchanged. */
#define DRM_ROCKET_PIN_CORE 0x04
struct drm_rocket_pin_core {
    __u32 core_index;
    __u32 reserved;
};
#define DRM_IOCTL_ROCKET_PIN_CORE _IOW('d', 0x40 + DRM_ROCKET_PIN_CORE, struct drm_rocket_pin_core)
#endif
