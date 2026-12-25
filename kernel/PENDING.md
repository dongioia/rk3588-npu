# Rocket upstream review

Before each mainline assessment, refresh the upstream trees, patch discussions,
Collabora branches and GitHub pull requests below. Record the date, revisions,
overlap with the local series, withdrawn proposals and gaps in coverage.
A posted patch, a maintainer commit and a released kernel are different states.
Check the actual source before applying a backport.

## 25 December 2026 · The series on Linux 7.4

I moved the series to the v7.4 tag. It is now [21 patches](README.md). The sections below this one use the numbers of
the older series for v7.4-rc4, where the IOMMU guard was patch 12 and the patches in between came one place earlier.

- **Patch 01** is Lucas Tanure's upstream fix. It replaces my page-table guard and will drop out with the next release.
- **Patches 10 and 14** drop out when Midgy Balon's RK3568 series is merged. v13 is the latest version I know.
- **Patches 02–04 and 06–09** wait for Igor Paunovic's DVFS series. Without it the NPU stays at 200 MHz.
- **Patches 11, 12, 17 and 18** have no upstream counterpart. They are what stands between this project and an
  unmodified kernel.
- **Patches 19 and 20** fix two power problems in my own register dump and in the reset path of patch 14. I exercised
  them with a [forced job timeout](diagnostics/README.md#force-a-job-timeout).
- **Patch 21** corrects patch 15 for firmware built from TF-A v2.15 or later, which
  [measures the NPU clock](https://github.com/ARM-software/arm-trusted-firmware/commit/d2d6928641ba). It belongs in
  patch 15 once somebody with such firmware has tested it.
- **Module unload.** Since [349a91a](https://github.com/torvalds/linux/commit/349a91af66d6a), `rocket_remove()` frees
  the device structure with the last core, but the managed clocks and resets of that core point into it and are
  released afterwards. On my board a reload then failed with "failed to get resets for core 0". The cause is my
  reading of the code. I have not reported it yet.
- **Fixes on the list.** Arun Iyengar's [teardown series, v4](https://lore.kernel.org/dri-devel/20261206-rocket-fixes-v4-4-75a6279bce98@gmail.com/T/)
  overlaps with patches 06, 14 and 20. I have not tried it.

## 24 December 2026 · Linux 7.4 released

Linux 7.4 is out. Its Rocket driver directory and `rockchip-iommu.c` have
the same Git object IDs as in v7.4-rc4, so the source this series changes
there is the same. I have not built or booted the series on the release tag yet.

- **Security fixes.** CVE-2026-157542, 157543, 157559 and 157560 concern
  Rocket. Their fixes ([9bca2b5](https://github.com/torvalds/linux/commit/9bca2b5f1a4fa93ed628d47e66d1d8df86937131),
  [d341ef0](https://github.com/torvalds/linux/commit/d341ef030f3ceb8bf25e462b23c0b4addc5d7380),
  [dce0eba](https://github.com/torvalds/linux/commit/dce0eba182f2e18c5b5312d6ca18eb23dce73531)
  among them) are already in v7.4-rc4, my base.
- **Patches 09 and 14.** Midgy Balon posted [v13 of the RK3568 driver series](https://lore.kernel.org/all/20261222134433.120031-1-midgy971@gmail.com/)
  on 22 December. Its 05/08 keeps the IOMMU domain attached and its 04/08
  resets the NPU before detaching. They replace my two backports once merged.
- **Patch 17.** Jiaxing Hu's [v19 for RK3576](https://lore.kernel.org/all/cover.1797916149.git.gahing@gahingwoo.com/)
  adds `GET_PARAM` as ioctl 0x04. My private core-pinning ioctl uses the
  same number and has to move or go.
- **Patch 12.** Lucas Tanure's fix is not in 7.4. It is in the tree for
  the next release. The overlap below still applies.
- **Patches 10 and 11.** The extensible submission and the batches were
  never sent to a list. Without them the engine does not start, so they
  are what stands between this project and an unmodified kernel.
- **Clock.** Released Linux has no frequency control for the NPU and it
  stays at 200 MHz.

## 22 December 2026 · Rockchip IOMMU overlap

I compared [Linux c912c0c](https://github.com/torvalds/linux/commit/c912c0c963de8cfd561de2f7711a06eb3a623f6c)
with f045703. Of the seven files, rockchip-iommu.c changed. Linux now
includes [Lucas Tanure's fix](https://github.com/torvalds/linux/commit/b62f4603b0d5415d92fec14200e46fdc8ad0c65c)
for walking a disabled MMU during fault reporting. It serializes
the handler against domain changes and checks the directory against
the attached domain. [Local patch 12](https://github.com/dongioia/rk3588-npu/blob/ea04c74/kernel/patches/0012-iommu-rockchip-do-not-walk-a-page-table-that-is-not.patch)
checks the identity domain, zero directory and page validity. I will
review the remaining checks before rebasing and avoid stacking both
fixes unchanged. I kept the v7.4-rc4 test tree as built.

The five other tips held. The four Rocket files in
[Mesa 6be795d](https://gitlab.freedesktop.org/mesa/mesa/-/tree/6be795dce2b70b8ddaf82e656932b622b81d9ca7/src/gallium/drivers/rocket)
matched e6c6daa. MR 47275 remained open. I found no further change to
the v11 decisions in the accessible list mirrors, forks or requests.
Direct list queries returned 403 and Collabora blocked file reads.

## 21 December 2026 · Small dense models

I compared [Linux f045703](https://github.com/torvalds/linux/commit/f0457033b41dc8e59db6532666f1f9024c1b4418)
with af48817 and [Mesa e6c6daa](https://gitlab.freedesktop.org/mesa/mesa/-/tree/e6c6daaa32a3eeb90d2c17e0bf74ec19e53844ad/src/gallium/drivers/rocket)
with 838f399. The seven Linux and four Mesa files matched. The other
five tips held. [Conor Dooley acknowledged v11 04/05](https://github.com/lore-kernel-org-archives/linux-rockchip.0/commit/6cc38b4f10b282e6795a4e70abd6b394aa908a9f)
for the RK3568 NPU IOMMU bindings. I found no evidence in that reply
of a merge. I found no change to local overlap in the accessible
mirrors, forks or requests. MR 47275 remained open. Direct list
queries returned 403 and Collabora challenged source requests.
I kept all 18 local patches.

## 21 December 2026 · Inference review

I checked [Linux af48817](https://github.com/torvalds/linux/commit/af48817af8c20ab2cf3ab5f93a104ed77efbff23)
against a3e4404 and [Mesa 838f399](https://gitlab.freedesktop.org/mesa/mesa/-/tree/838f399569e74ddb9dd29f93cec5409273fd9c21/src/gallium/drivers/rocket)
against 103bc13. The other five branch tips held. The seven files on
each readable Linux tree and four Mesa Rocket files matched. I found
no change to the v11 decisions or local overlap in the accessible
mirrors, forks or requests. Mesa MR 47275 remained open. I used the
GitHub contents API after raw file limits. Direct list queries returned
403 and Collabora challenged source requests. I kept all 18 local patches.

## 21 December 2026 · Inkling full graph

I repeated the upstream checks before running the native graph.
The six branch tips and Mesa 103bc13 held. I found no changes in
the seven files on each readable Linux branch, the four Mesa Rocket
files or the v11 decisions below. Mesa MR 47275 remained open.
I used the GitHub contents API after raw file rate limits. Direct
list queries returned 403. Collabora served challenges for source
files. I kept the driver unchanged.

## 21 December 2026 · Inkling column scheduling

I compared [linux-next 742bc5b](https://kernel.googlesource.com/pub/scm/linux/kernel/git/next/linux-next/+/742bc5bf1c12d4ca86de3d45fc3347781332dd54)
with 1c7085b. All seven files matched. The other five branch tips
and Mesa 103bc13 held. Mesa MR 47275 remained open. I found an open
[FreeRKNPU proposal in a llama.cpp fork](https://github.com/allbilly/llama.cpp/pull/1)
for F32 matrix multiplication. It concerns a userspace backend.
I found no change to the v11 decisions in the accessible sources.
Direct list queries returned 403. I used the GitHub contents API after
raw file rate limits. Collabora served challenges for source files.

## 21 December 2026 · S9 worker timings

I compared [Linux a3e4404](https://github.com/torvalds/linux/commit/a3e4404bbb721136a8b0ba045562e1288db9ecf3)
with 64d0b2e and [Mesa 103bc13](https://gitlab.freedesktop.org/mesa/mesa/-/tree/103bc1356299e752dadf467029ee105ec2b62ab7/src/gallium/drivers/rocket)
with 05a72d9. The seven Linux files and four Mesa Rocket files
matched. The other five branch tips held. I found no change to the
v11 decisions below in the accessible mirrors, branches or requests.
Mesa MR 47275 was still open. I used the GitHub contents API after
raw file rate limits. Direct list queries returned 403. Collabora
served challenges for the source files. I kept the driver unchanged.

## 21 December 2026 · Parallel experts

I repeated the branch, mail and patch checks before the parallel run.
The six kernel tips stayed put. At [Mesa 05a72d9](https://gitlab.freedesktop.org/mesa/mesa/-/tree/05a72d92000b03034952e0216239ebdf4abb4503/src/gallium/drivers/rocket)
the four Rocket files matched 2f47739. MR 47275 remained open.
I found no change to the decisions below in the accessible sources.
I used the GitHub contents API after raw file rate limits. Direct
list queries returned 403 and Collabora raw files remained behind
challenge pages.

## 21 December 2026 · Inkling timing run

I checked [drm-misc-next 1223ebe](https://gitlab.freedesktop.org/drm/misc/kernel/-/tree/1223ebe9604b2eca5d8f56c15a239b03ae332a83)
against 69c77d0. The seven files in the driver snapshot matched.
The other five branch tips stayed put. At
[Mesa 2f47739](https://gitlab.freedesktop.org/mesa/mesa/-/tree/2f477392bc2fdba5f045c50b538129bd379ac03e/src/gallium/drivers/rocket)
the four Rocket files matched 47d05f5. MR 47275 remained open.
I found no change to the decisions below in the accessible mirrors,
forks or pull requests. I used the GitHub contents API after raw
file rate limits. Direct list queries returned 403 and Collabora
raw links still returned challenge pages.

## 21 December 2026 · Placement review

I rechecked the six branch tips in the [driver snapshot](#21-december-2026--driver-snapshot).
They stayed at the same revisions. At [Mesa 8a95af8](https://gitlab.freedesktop.org/mesa/mesa/-/tree/8a95af82c82ab1a2ffed614e27a6fab35b09cf99/src/gallium/drivers/rocket)
I compared rkt_regcmd.c, registers.xml, rkt_ml.c and rkt_task.c
byte for byte with cc8898b. All four matched. MR 47275 remained
open. I found no change to the decisions below in the accessible
mail mirrors, PRs or forks. Direct list queries still returned 403.
Collabora raw files remained behind a challenge page.

Before the base-8 test I repeated this search. The six tips above
and the four Rocket files at [Mesa 47d05f5](https://gitlab.freedesktop.org/mesa/mesa/-/tree/47d05f5536bacf1807a4a8378e2d43b91688d708/src/gallium/drivers/rocket)
still matched the placement review. I found no new relevant patch
in the accessible sources. The same list and Collabora gaps remain.

## What I would port after the product test

I ran `git apply --check` against the [18-patch tree](../results/v7.4-rc4/kernel-series.txt)
without the optional diagnostic. Neither patch file from Armbian
12004 applied cleanly. Of the nine v11 driver and IOMMU messages,
only 01 and 09 applied individually. I also checked the combined
diff in order. It hit conflicts starting in 02, including
rocket_device.h and rocket_drv.c. This checks patch context only.

| Change | Decision for this RK3588 build |
| --- | --- |
| [Armbian DVFS bundle](https://github.com/KingFalse/build/blob/449a36eeb4954144511d4e2f7630a43ca3ecded4/patch/kernel/archive/rockchip64-7.4/rocket-rk3588-dvfs-01-v2.patch) | Keep local 01–03 and 05–08. The bundle covers the same core slots, OPP table, frequency scaling and cooling. Keep local clock verification and pre-park in 15–16. |
| [Jiaxing Hu's idle check](https://github.com/KingFalse/build/blob/449a36eeb4954144511d4e2f7630a43ca3ecded4/patch/kernel/archive/rockchip64-7.4/rocket-rk3588-dvfs-02-switch-between-jobs.patch) | First candidate for a separate reliability patch if rates can change under load. Preserve the local recovery path. |
| v11 01–03, 06, 09 and [Armbian 11995](https://github.com/armbian/build/pull/11995) | Leave out the RK356x enablement. Keep RK3588 command pairs and its existing DMA addressing. |
| v11 04–05 | Review together when rebasing 09 and 14. The new reset lock also serializes buffer mapping and unmapping. Check the VM lock, runtime power references and shutdown order as a unit. |
| v11 07 | Review partial allocation cleanup separately. The local error path calls the shmem free helper directly. Changing only that call to a GEM put would invoke a destructor that assumes a valid VM and mapping. |
| v11 08 | Keep local 10. The loop already stops at the first rejection and returns its error. Earlier accepted jobs still need their own completion checks. |

Hu's patch acquires the job locks in core order. It releases the
busy core's lock while waiting and returns EBUSY on timeout. In this
tree I would cover both the OPP transaction in rocket_devfreq_set_rate
and the direct clock recovery in rocket_devfreq_park_locked. I would
keep rate verification inside the OPP callback, check reset.pending
as well as in_flight_job and let the IRQ thread finish while waiting.
The local suspend path already propagates a parking error.

Before enabling it I would check lock ordering, a busy transition
with no clock change, idle recovery, suspend and the 200 MHz park.
The [product test](diagnostics/PARITY.md) held the NPU at 1 GHz.
It gives no estimate of the benefit of dynamic scaling and no
evidence that a rate change caused the mixed timeout.

I also checked the [Mesa 47275 diff](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47275/diffs)
at 5d8ccde629ea. I would reuse its idea of preparing jobs once and
ending a group at an externally visible output. The proposed grouping
thresholds of 256 tasks and four billion MACs belong to that scheduler.
The diff does not request my private hardware chain flag. I would
keep the current chain lengths and verify dependencies and output
lifetimes before trying a different userspace grouping.

## 21 December 2026 · Driver snapshot

I checked the following revisions before comparing command layouts.

| Source | Revision |
| --- | --- |
| [Torvalds](https://github.com/torvalds/linux/tree/64d0b2eb8742862beb59c400a33fafcf924f1165) | 64d0b2eb8742 |
| [linux-next](https://kernel.googlesource.com/pub/scm/linux/kernel/git/next/linux/+/1c7085b7b1c1af7a491a7c8275f02acb853e4045) | 1c7085b7b1c1 |
| [drm-next](https://gitlab.freedesktop.org/drm/kernel/-/tree/d38fec6627e2e412506457d1c17f38a68e9bce38) | d38fec6627e2 |
| [drm-misc-next](https://gitlab.freedesktop.org/drm/misc/kernel/-/tree/69c77d089100a3016a24a3c58e3ec6accc5f5ba1) | 69c77d089100 |
| [drm-misc-fixes](https://gitlab.freedesktop.org/drm/misc/kernel/-/tree/262cdc0d60f0f12083f457a639e25d89cd1e2409) | 262cdc0d60f0 |
| [Collabora rockchip-devel](https://gitlab.collabora.com/hardware-enablement/rockchip-3588/linux/-/tree/35a86880f1cc1503a297c0b950d258cb069e9fa4) | 35a86880f1cc |

For the first five trees I compared the Rocket driver, job, GEM and UAPI
files, Rockchip IOMMU, RK3588 base DTS and Panthor device code with the
earlier 21 December snapshot. All seven matched their previous versions in each tree.

Midgy Balon posted [v11](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/36934b33987a442ccfbbe9ee53663cab460f3461/m) for RK3568.
It separates nine driver patches from the five [device tree changes](https://github.com/lore-kernel-org-archives/linux-rockchip.0/blob/3930c711359a8effa044c8c907b6dec000f3600a/m).
I found the driver series on the lists and could not confirm it in
the checked trees. I kept all 18 local patches.

- [04](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/44cfae266cd654af44c784002fea9da88346a981/m) overlaps local 14 on reset before IOMMU detach.
  I would compare reset locking and buffer creation during reset before rebasing.
- [05](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/7525d28fa9e5d88f286e52ed5fae713b05b70fcc/m) overlaps local 09 on retaining the domain.
  Following Sidong Yang's review, v11 pairs runtime PM acquisition and
  release even if the core was active. My 09 has a different detach path.
- [06](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/c666f9261a434d57104cd4a8d7f62f714322c3f8/m) counts single 64-bit commands on RK3568.
  RK3588 still counts pairs. I see no reason here to change the RK3588
  fetch count or re-enable mixed DPU chains.
- [07](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/b0ff55b0bbe4c06f5c3aba612881b05d64bd531c/m) revises GEM cleanup after failed setup.
  The low-memory constraint targets 32-bit DMA. [09](https://github.com/lore-kernel-org-archives/linux-rockchip.0/blob/bd86b1354fb79cb571a2e19a116ef1b1d3d5f89f/m)
  limits RK3568 NPU IOMMU page tables. [Diederik de Haas](https://github.com/lore-kernel-org-archives/linux-rockchip.0/blob/14b11d8fd750876f4c143d43fa308926fa86b8f3/m)
  asked for a source link in the related DTS commit message.
- Jiaxing Hu's [08](https://github.com/lore-kernel-org-archives/dri-devel.2/blob/a82d7dea3e3133c5d2e7e29ef6f9ddc2e9097593/m) stops at the first job
  rejected during submission. Local 10 already checks that return value.
  Earlier jobs can remain queued. This does not report a later hardware
  timeout or replace the local batch and buffer wait changes (11 and 18).

The cover letter reports v11 tests on ROCK 3B. The RK3588 results
in that letter refer to an earlier revision. I have no v11 timings
on the ROCK 5B+.

I also checked KingFalse's open [Armbian PR 12004](https://github.com/armbian/build/pull/12004)
at [449a36e](https://github.com/armbian/build/commit/449a36eeb4954144511d4e2f7630a43ca3ecded4).
It restores Igor Paunovic's DVFS work for Armbian 7.4 and includes
Jiaxing Hu's change to wait for idle cores before switching rates.
The first overlaps my frequency and cooling patches. My devfreq
target lacks the second change's all-core job lock check. I kept
the clock fixed during the bank test. The PR reports Orange Pi 5
Ultra results. I did not apply those patches.

At [Mesa cc8898b](https://gitlab.freedesktop.org/mesa/mesa/-/tree/cc8898bac5ce2b0b91cb58635e05c43dcb57d155/src/gallium/drivers/rocket),
I found the same register map, command builder, ML and task sources
as at dbcd637462b1.

I checked the dri-devel and linux-rockchip mirrors, GitHub forks,
PRs including [Armbian 11995](https://github.com/armbian/build/pull/11995),
SCMI and Mesa. [Mesa 47275](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47275)
remained open. Direct list queries returned 403. I checked four
Torvalds files through the GitHub contents API.
Collabora exposed branch and open MR metadata but the raw links
returned challenge pages. The searches may miss other changes.

## 20 December 2026 · K256 accumulation

[Torvalds moved to 1e61db4fe7c3](https://github.com/torvalds/linux/tree/1e61db4fe7c354e8414e0ea90424301678ab0d41).
I compared the seven files listed under H0 with the T5.31 snapshot.
All matched, including Panthor after decoding the previous contents
API response. The other five branch tips stayed put. I repeated the
GitHub searches and checked the DRM and Rockchip list mirrors.
Direct list searches returned 403. Collabora branch metadata was
available but raw source requests returned challenge pages or HTTP 500.
[Mesa 47275](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47275)
remains a separate submission and layout proposal. I used the existing
INT8 command generator. This experiment changes weight packing and
reduction in userspace and leaves the kernel series unchanged.

## 19 December 2026 · Grouped Inkling submissions

[Torvalds moved to a7074f67f842](https://github.com/torvalds/linux/tree/a7074f67f842e58e67310f62c9c6cf7f575798ec).
I compared the seven files listed under H0 with the previous snapshot.
All matched. I used the GitHub contents API for Panthor after a 429.
The five other tips stayed put. I repeated the GitHub repository and
PR searches and checked the two list mirrors. Direct lore searches
returned 403 and Collabora raw files still returned a challenge page.
[Mesa 47275](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47275)
remains open. Its submission and layout work overlaps this experiment
in scope. I used the existing Rocket userspace provider and left the
18 kernel patches unchanged.

## 19 December 2026 · Inkling equal-input tests

[Torvalds moved to e457975f8ddb](https://github.com/torvalds/linux/tree/e457975f8ddb92f7d22a13d6539e5eb6400216d9).
The same seven files listed under H0 still match byte for byte.
The other five tips were unchanged. I repeated the GitHub and Mesa
checks. GitHub rejected the repository search with HTTP 403. I used
mirrors for the DRM and Rockchip lists after direct 403 responses.
Collabora source requests still returned a challenge page. These gaps
limit the review. I made no changes to the kernel series.

## 19 December 2026 · H0

[Torvalds moved to b8aedefa151e](https://github.com/torvalds/linux/tree/b8aedefa151e1ed1e9bfae116f751307173fa179).
Rocket job, driver, GEM, UAPI, Rockchip IOMMU, RK3588 base device tree
and Panthor device sources matched the preceding snapshot byte for byte.
I fetched the UAPI and device tree through the GitHub contents API after
two raw requests hit rate limits. The five other branch tips below stayed
put. I repeated the submission searches with the same direct lore and
Collabora source limitations.

## 19 December 2026 · Shared memory review before T5.29

I rechecked the six branch tips listed below. They were unchanged.
I compared Rocket job, driver, GEM and UAPI files across Torvalds,
linux-next, drm-next, drm-misc-next and drm-misc-fixes. The UAPI matched
in all five. The job sources differ, including where they acquire object
fences. The [Torvalds GEM implementation](https://github.com/torvalds/linux/blob/01501348095533e86c662735e2b45e32950f77a6/drivers/accel/rocket/rocket_gem.c)
synchronizes CPU and device access. I found no basis for treating a
shared allocation as an automatically synchronized Vulkan input.

I checked Collabora branch and merge request metadata, GitHub patches,
mail mirrors and Mesa Rocket requests including [47275](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47275).
Collabora raw file requests returned an anti-bot page and direct lore
queries returned HTTP 403. Coverage is partial. I have no verified
upstream change that removes the need to test buffer import and fences
on the board. I am keeping the local series unchanged.

## 19 December 2026 · T5.20 submission check

I checked [Torvalds at 015013480955](https://github.com/torvalds/linux/tree/01501348095533e86c662735e2b45e32950f77a6)
and [drm-misc-fixes at 5fe591913550](https://gitlab.freedesktop.org/drm/misc/kernel/-/tree/5fe591913550e288e3f19ef56d22f50481b397e8).
I compared rocket_job.c, panthor_device.c, rk3588-base.dtsi and
rockchip-iommu.c with yesterday's snapshots in each tree. The four
files matched their respective snapshots. Linux-next, drm-next,
drm-misc-next and Collabora rockchip-devel still pointed to
1c7085b7b1c1, 43e52d5ab5d7, 078561e859fc and 7ab4c4bc9. I found
no open MR in the Collabora RK3588 project. I also checked the
Torvalds UAPI and searched GitHub commits, forks and pull requests,
including [RK3568 board results](https://github.com/gahingwoo/linux-rockchip-npu/pull/5)
and [the Rocket backend](https://github.com/happyme531/rknpu2_matmul_open/pull/5).

Direct lore requests returned 403. The dri-devel and linux-rockchip
archives contain the RK3568 support series and [v8 IOMMU discussion](https://github.com/lore-kernel-org-archives/linux-rockchip.0/commit/c8d142a5b1793dd9835f1251560c906732383935).
I could not confirm the disposition of every revision or withdrawal.
[Mesa MR 47275](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47275)
remained open at 5d8ccde629ea. I used Pufan Jin's idea of preparing
stable work ahead of submission as a reference. I reused register
words in userspace and kept the existing per-task completion path.
I made no driver change and imported no Mesa code.

## Trees checked on 18 December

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
