# Rocket upstream review · 18 December 2026

Before each mainline assessment, refresh the upstream trees, patch discussions,
Collabora branches and GitHub pull requests below. Record the date, revisions,
overlap with the local series, withdrawn proposals and gaps in coverage.
A posted patch, a maintainer commit and a released kernel are different states.
Check the actual source before applying a backport.

## Trees checked

I compared all 13 Git blobs in drivers/accel/rocket. This comparison excludes
the device trees, IOMMU driver, UAPI headers and board configuration.

- [Torvalds](https://github.com/torvalds/linux/tree/93204efc930bd7e1d6c4ac323e77b7d1bd856023/drivers/accel/rocket),
  v7.4-rc4 before my patches and Collabora
  [rockchip-devel](https://gitlab.collabora.com/hardware-enablement/rockchip-3588/linux/-/tree/7ab4c4bc/drivers/accel/rocket)
  match. The Collabora project returned no open merge requests. Its two
  NPU test branch tips date from 2025.
- [linux-next](https://kernel.googlesource.com/pub/scm/linux/kernel/git/next/linux-next/+/4ec6bc80cce1534fe02ad10f031a47952b7affa7/drivers/accel/rocket/)
  matches [drm-next](https://gitlab.freedesktop.org/drm/kernel/-/tree/drm-next/drivers/accel/rocket).
  Only rocket_core.c and rocket_job.c differ from Torvalds. Alongside
  diagnostic and fence API changes, I found commits to
  [validate handle counts](https://gitlab.freedesktop.org/drm/kernel/-/commit/a4569e3b2081b9d64490d425d1e5bce0ba2a74f8),
  [collect dependencies before arming](https://gitlab.freedesktop.org/drm/kernel/-/commit/ce9f76505618a12fc0d3b6d38fe51454de639842)
  and [propagate submission errors](https://gitlab.freedesktop.org/drm/kernel/-/commit/3185975d75f8e72f2db52e3e2ce73e26eb674f9c).
  I also checked [drm-misc-next and drm-misc-fixes](https://gitlab.freedesktop.org/drm/misc/kernel/-/branches).
  Review partial failures against local patches 10, 11 and 18 before rebasing.

## Open work and overlap

I used GitHub mirrors of dri-devel and linux-rockchip because direct lore
search returned 403. The links point to the archived messages. The search
focused on recent Rocket threads and cannot exclude unindexed submissions.

| Series | Decision for this project |
| --- | --- |
| [Teardown v4](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/37c3d0ca0e5b9f493b1ea353ac8484ea0b25c62e/m) | First priority. Compare with 05, 09, 14 and 17. An [RK3588 report](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/12f297532f0d9471989f40da2980af9bb161bf81/m) saw zero timeouts in 40 forced exits with the series versus eight in ten without. Reproduce separately and check pinned scheduler lifetime. |
| [BO creation and prep v2](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/2cb0880e7d5cf56e9b7303f5fb92724bc0b5c16d/m) | Check large mappings and synchronization with 18. A separate [duplicate](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/2ae2a55536bdeabd5233dc1f853234cbbdea4579/m) was withdrawn. |
| [Midgy Balon, RK3568 RFC v8](https://github.com/lore-kernel-org-archives/linux-rockchip.0/blob/9364f2a684b27eaad7fad7c857cf60ebefe3ec7f/m) | 08 overlaps 14. Our 09 already backports the persistent domain idea from v4. Compare v8 09 for lifetime and locking, avoid stacking. Read the [RK3588 test and caveats](https://github.com/lore-kernel-org-archives/linux-rockchip.0/blob/dbe83a2da455aef6796185c06d3373239b9d258a/m) and [Jiaxing Hu on replay risk in 12](https://github.com/lore-kernel-org-archives/linux-rockchip.0/blob/3c33f825091cee3a163d242de65abcb2ed8a8991/m). |
| [DVFS v2 discussion](https://github.com/lore-kernel-org-archives/linux-rockchip.0/blob/21db11b7332abfcc813774018b8be27c64b8c01b/m) | Compare with 01–08, 15 and 16. Verify firmware, regulator and board differences before transferring results. |
| [fdinfo v6](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/22825d8e5deade4271e84c12982dc79e28b29bf2/m) | Candidate for per-client usage measurement. Retain independent timing and IRQ checks. |
| [Independent job parallelism](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/92947af7f6ebad0e09be5d3af708a451a2cb3401/m) | The author requested withdrawal after a multi-client regression. |

## Other repositories

I reviewed open GitHub matches including [RK3568 logs](https://github.com/gahingwoo/linux-rockchip-npu/pull/5),
[an alternative driver](https://github.com/antonioacg/rknpu-rk3588/pull/6)
and [vendor MMU work](https://github.com/rockchip-linux/kernel/pull/390).
These have different targets. For userspace compare
[Mesa batching](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47275)
and [displague's concurrent MoE split](https://github.com/displague/ggml-rocket/pull/1).
The latter is an independent comparison for future CPU/NPU overlap.
I found it after implementing the CPU experiment. I imported no code or
kernel changes in this review.

## T5.17 GPU clock check, 18 December 2026

I checked Panthor clock acquisition, the RK3588 GPU node, Rocket job
submission and the Rockchip IOMMU source at the following revisions.
This refresh covers four files per tree. It does not replace a full
kernel diff.

| Tree | Revision |
|---|---|
| Torvalds | f9a8dc781b30 |
| linux-next | 1c7085b7b1c1 |
| drm-next | 43e52d5ab5d7 |
| drm-misc-next | 078561e859fc |
| drm-misc-fixes | 8664f995fb9e |
| Collabora rockchip-devel | 7ab4c4bc9 |

In these snapshots I found neither the Panthor bus-clock field nor
the matching four-clock RK3588 node. The open [Beryllium PR 10](https://github.com/beryllium-org/linux-beryllium/pull/10)
describes the 850 MHz limit and the dependency on the bus clock.
My source was the earlier local 7.4-beryllium branch carrying Jonas
Karlman's RFC. I kept its four changes separate from the 18-patch
Rocket series. See [the experiment](GPU-SCMI.md).

The Collabora project returned no open merge requests. I also checked
GitHub PR search and Mesa's open Rocket work including batching MR
47275. Direct lore queries returned HTTP 403. The linux-rockchip
and dri-devel GitHub archive searches still surfaced the RK3568 RFC
v6 and Rocket v8 IOMMU discussion listed above. I could not establish
the current mailing-list disposition of the complete GPU RFC.
