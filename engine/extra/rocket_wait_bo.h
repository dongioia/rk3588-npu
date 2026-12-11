/* SPDX-License-Identifier: MIT */
#ifndef _K74_PRIVATE_ROCKET_WAIT_BO_H
#define _K74_PRIVATE_ROCKET_WAIT_BO_H
#include <linux/ioctl.h>
#include <linux/types.h>

/* Private experiment. Absolute CLOCK_MONOTONIC deadline. One writer on a
 * private BO; submit and retire must be serialized by the caller. Cache
 * synchronization remains the responsibility of PREP_BO/FINI_BO.
 */
#define DRM_ROCKET_WAIT_BO_STATUS 0x05
struct drm_rocket_wait_bo_status {
	__u32 handle;
	__u32 reserved;
	__u64 deadline_ns;
};
#define DRM_IOCTL_ROCKET_WAIT_BO_STATUS \
	_IOW('d', 0x40 + DRM_ROCKET_WAIT_BO_STATUS, struct drm_rocket_wait_bo_status)
#endif
