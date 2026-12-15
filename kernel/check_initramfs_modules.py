"""Verify the uncompressed .ko modules of an early newc + zstd initramfs.

Usage: check_initramfs_modules.py IMAGE RELEASE
Success prints one archive path per line; any failure prints on stderr
and exits 1. Nothing is extracted to disk.
"""
import argparse
import struct
import subprocess
import sys
from pathlib import Path

from read_initramfs import parse_newc, unpack_image

EHDR = struct.Struct("<16sHHIQQQIHHHHHH")
SHDR = struct.Struct("<IIQQQQIxxxxQQ")
ELFCLASS64 = 2
LITTLE_ENDIAN = 1
ET_REL = 1
EM_AARCH64 = 183
PROGBITS = 1
STRTAB = 3
NOBITS = 8
VERMAGIC = b"vermagic="
MODULE_PREFIX = b"usr/lib/modules/"
COMPRESSED_MAGICS = ((b"\x1f\x8b", "gzip"), (b"\x28\xb5\x2f\xfd", "zstd"),
                    (b"\xfd7zXZ\x00", "xz"), (b"BZh", "bzip2"))


def describe(name):
    return name.decode("utf-8", "replace")


def cstring(data, start, end, label):
    if start >= end:
        raise ValueError(f"{label}: section name index outside string table")
    nul = data.find(b"\0", start, end)
    if nul < 0:
        raise ValueError(f"{label}: unterminated string in table")
    return data[start:nul]


def check_module(label, payload, release):
    """Require an ELF64 little endian AArch64 ET_REL with one matching vermagic."""
    for magic, kind in COMPRESSED_MAGICS:
        if payload.startswith(magic):
            raise ValueError(f"{label}: compressed module ({kind}) not handled")
    if len(payload) < EHDR.size or payload[:4] != b"\x7fELF":
        raise ValueError(f"{label}: not an ELF object")
    if payload[4] != ELFCLASS64:
        raise ValueError(f"{label}: ELF class {payload[4]} is not ELF64")
    if payload[5] != LITTLE_ENDIAN:
        raise ValueError(f"{label}: not little endian")
    header = EHDR.unpack_from(payload)
    e_type, e_machine = header[1], header[2]
    e_shoff, e_shentsize, e_shnum, e_shstrndx = header[6], header[11], header[12], header[13]
    if e_type != ET_REL:
        raise ValueError(f"{label}: e_type {e_type} is not ET_REL")
    if e_machine != EM_AARCH64:
        raise ValueError(f"{label}: e_machine {e_machine} is not AArch64")
    if e_shentsize != SHDR.size or e_shnum == 0 or e_shstrndx >= e_shnum:
        raise ValueError(f"{label}: invalid section table parameters")
    table_end = e_shoff + e_shnum * e_shentsize
    if e_shoff < EHDR.size or table_end > len(payload):
        raise ValueError(f"{label}: truncated section table")
    headers = [SHDR.unpack_from(payload, e_shoff + i * e_shentsize)
               for i in range(e_shnum)]
    for sh in headers:
        if sh[1] != NOBITS and sh[4] + sh[5] > len(payload):
            raise ValueError(f"{label}: section data outside file")
    strtab = headers[e_shstrndx]
    if strtab[1] != STRTAB:
        raise ValueError(f"{label}: string table type {strtab[1]} is not SHT_STRTAB")
    if strtab[4] + strtab[5] > len(payload):
        raise ValueError(f"{label}: invalid string table")
    modinfos = [sh for sh in headers
                if cstring(payload, strtab[4] + sh[0], strtab[4] + strtab[5], label) == b".modinfo"]
    if len(modinfos) != 1:
        raise ValueError(f"{label}: found {len(modinfos)} .modinfo sections")
    sh = modinfos[0]
    if sh[1] != PROGBITS:
        raise ValueError(f"{label}: .modinfo type {sh[1]} is not SHT_PROGBITS")
    body = payload[sh[4]:sh[4] + sh[5]]
    entries = [entry for entry in body.split(b"\0") if entry.startswith(VERMAGIC)]
    if len(entries) != 1:
        raise ValueError(f"{label}: expected one vermagic entry, found {len(entries)}")
    first_field = entries[0][len(VERMAGIC):].split(b" ", 1)[0]
    if first_field != release:
        raise ValueError(f"{label}: vermagic {describe(first_field)} != {release.decode()}")


def check_image(path, release):
    """Return every .ko path of the image after validating all of them."""
    early, records = unpack_image(path)
    early_records, _ = parse_newc(early)
    if b"init" not in records and b"init" not in early_records:
        raise ValueError("no init entry in the image")
    prefix = MODULE_PREFIX + release + b"/"
    modules = []
    for section, section_records in (("early", early_records), ("main", records)):
        for name, (_, payload, _) in section_records.items():
            if name.endswith(b".ko"):
                if not name.startswith(prefix):
                    raise ValueError(
                        f"{describe(name)}: {section} entry outside "
                        f"{MODULE_PREFIX.decode()}{release.decode()}/")
                check_module(describe(name), payload, release)
                modules.append(name)
            elif b".ko." in name:
                raise ValueError(f"{describe(name)}: compressed module not handled")
    if not modules:
        raise ValueError("no .ko module in the image")
    return modules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("release")
    args = parser.parse_args()
    release = args.release.encode()
    if not release or b"/" in release or b"\0" in release:
        print(f"check_initramfs_modules: invalid release {args.release!r}",
              file=sys.stderr)
        return 1
    try:
        modules = check_image(args.image, release)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"check_initramfs_modules: {error}", file=sys.stderr)
        return 1
    for name in modules:
        sys.stdout.buffer.write(name + b"\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
