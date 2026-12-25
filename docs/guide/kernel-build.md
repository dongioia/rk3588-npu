# Kernel: patch, build, boot once

I use Linux 7.4 with [21 patches](../../kernel/README.md) and [one configuration file](../../kernel/config/rock-5b-plus.config). This page goes from the sources to a test boot that leaves your usual kernel as the default. The recorded checksums are in [kernel-7.4.txt](../../results/kernel-7.4.txt).

Build on an arm64 Linux machine, or cross-compile with `CROSS_COMPILE=aarch64-linux-gnu-`. I used GCC 16.1.1, GNU Make 4.4.1 and pahole for the BTF data; the kernel lists [everything else it needs](https://docs.kernel.org/process/changes.html). The build needs about 11 GB.

## 1. Sources and patches

```sh
repo=/absolute/path/to/rk3588-npu
git clone --depth=1 -b v7.4 https://github.com/torvalds/linux.git linux && cd linux
git rev-parse HEAD                # 87b69755cfd30f028f8f8822a7f1ea88036f7d88
git am "$repo"/kernel/patches/00*.patch
git rev-parse 'HEAD^{tree}'       # 11c05babe912efb1858f36909a47c919118e06f5
```

`git am` needs a name and an e-mail address in your Git configuration. If the last line prints another tree, stop: these are not the sources I tested.

## 2. Configuration

```sh
export ARCH=arm64 LOCALVERSION=
out=/absolute/path/to/an/empty/directory
cp "$repo/kernel/config/rock-5b-plus.config" "$out/.config"
make O="$out" olddefconfig
make -s O="$out" kernelrelease    # 7.4.0-npu-repo
```

The configuration starts from the one of the Beryllium OS 7.4 package. I changed three things:

- `CONFIG_VSI_IOMMU=y`, because hardware AV1 decoding on the RK3588 sits behind it.
- `CONFIG_ROCKCHIP_DW_DP` off. The ROCK 5B+ device tree leaves the USB-C controller off, and with this driver the display never starts.
- BTF type information and `sched_ext` on.

With another compiler, `olddefconfig` changes the lines that describe the toolchain. Nothing else should change.

## 3. Build

```sh
make O="$out" -j"$(nproc)" Image modules
make O="$out" rockchip/rk3588-rock-5b-plus.dtb
stage=/absolute/path/to/a/staging/directory
make O="$out" modules_install INSTALL_MOD_PATH="$stage/usr" INSTALL_MOD_STRIP="--strip-debug --keep-section=.BTF"
```

Do not use `INSTALL_MOD_STRIP=1`: it also removes the BTF data. Stripped this way the modules take 225 MB instead of several gigabytes.

The usual device tree works for the NPU with nothing connected to HDMI, and the Linux 7.4 numbers use it. The numbers measured on 7.4-rc4 used patch 5, a variant with the display controller off. I have not tested the NPU while the board drives a monitor. To build the variant, add its name to the Makefile of the folder:

```sh
echo 'dtb-$(CONFIG_ARCH_ROCKCHIP) += rk3588-rock-5b-plus-npu.dtb' >> arch/arm64/boot/dts/rockchip/Makefile
make O="$out" rockchip/rk3588-rock-5b-plus-npu.dtb
```

## 4. Install it next to your kernel

Copy `Image`, the device tree and `usr/lib/modules/7.4.0-npu-repo` to the board. Never unpack an archive with a `lib/` folder at its root: on most distributions `/lib` is a link and the archive would replace it.

```sh
rel=7.4.0-npu-repo
sudo install -d /boot/k74-npu-test
sudo install -m 644 Image rk3588-rock-5b-plus.dtb /boot/k74-npu-test/
sudo cp -r --no-preserve=ownership usr/lib/modules/$rel /usr/lib/modules/
sudo depmod $rel
```

Create the initramfs with your distribution's tool, for example `mkinitcpio -k $rel -g /boot/k74-npu-test/initramfs.img` on Arch or `dracut --kver $rel /boot/k74-npu-test/initramfs.img` elsewhere.

Add the menu entry as an executable file `/etc/grub.d/45_npu_test`. `grub-mkconfig` overwrites everything else, and a name that sorts before `10_linux` would make the test kernel the default. Take the `search` and `linux` lines from your working entry in `/boot/grub/grub.cfg` and keep the prefix of its paths: `/k74-npu-test/` with a separate boot partition, `/boot/k74-npu-test/` without one, `/@/boot/k74-npu-test/` on a Btrfs subvolume named `@`.

```sh
#!/bin/sh
cat <<'GRUB'
menuentry 'RK3588 NPU test' --id npu-test {
  search --no-floppy --fs-uuid --set=root YOUR-BOOT-UUID
  linux /boot/k74-npu-test/Image YOUR-USUAL-ARGUMENTS panic=10
  devicetree /boot/k74-npu-test/rk3588-rock-5b-plus.dtb
  initrd /boot/k74-npu-test/initramfs.img
}
GRUB
```

## 5. Boot it once

```sh
grep '^GRUB_DEFAULT' /etc/default/grub
sudo grub-mkconfig -o /boot/grub/grub.cfg
sudo grub-reboot npu-test
sudo reboot
```

`grub-reboot` needs `GRUB_DEFAULT=saved` and a boot partition that GRUB can write. GRUB cannot write to Btrfs. There the one-time choice is never cleared and every later boot starts the test kernel again. On such a system pick the entry by hand in the menu, or keep the GRUB environment file on the FAT boot partition as I do.

After the test boot `sudo grub-editenv list` must show an empty `next_entry`. Then a normal reboot or a power cycle returns to your usual kernel.

## 6. Check it

```sh
uname -r                          # 7.4.0-npu-repo
sudo modprobe rocket && ls /dev/accel
```

Three things look alarming and are not:

- The network interface can get another name. Mine is `end0` on the Beryllium kernel and `enP4p65s0` here. Check this before you boot if your network configuration names the interface and you have no other way in.
- With nothing connected to HDMI, a sound server fills the log with `hdmi-audio-codec ... ASoC error (-19)` at login.
- After a kernel fault, a reboot can wait up to ten minutes for the systemd reboot watchdog.

Continue with the [engine](engine-build.md) and the [service](../../service/README.md).
