"""Read an early newc archive followed by a zstd-compressed newc archive."""
import argparse
from pathlib import Path
import subprocess
import sys


def parse_newc(data):
    """Return ordered records keyed by byte name and the offset after the trailer."""
    records = {}
    pos = 0
    while True:
        start = pos
        head = data[pos:pos + 110]
        if len(head) != 110 or head[:6] != b"070701":
            raise ValueError(f"missing or invalid newc header at {pos}")
        if any(c not in b"0123456789abcdefABCDEF" for c in head[6:]):
            raise ValueError(f"invalid hexadecimal field at {pos}")
        fields = [int(head[i:i + 8], 16) for i in range(6, 110, 8)]
        pos += 110
        end = pos + fields[11]
        if fields[11] < 2 or end > len(data) or data[end - 1] != 0:
            raise ValueError(f"invalid name at {pos}")
        name = data[pos:end - 1]
        if b"\0" in name or name in records:
            raise ValueError(f"embedded NUL or duplicate name at {pos}")
        payload = (end + 3) & ~3
        end = payload + fields[6]
        pos = (end + 3) & ~3
        if pos > len(data):
            raise ValueError(f"truncated newc record at {start}")
        records[name] = (fields, data[payload:end], data[start:pos])
        if name == b"TRAILER!!!":
            if fields[6]:
                raise ValueError("nonempty trailer")
            return records, pos


def unpack_image(path):
    """Preserve the early bytes and every main record including its alignment."""
    blob = Path(path).read_bytes()
    _, end = parse_newc(blob)
    offset = (end + 511) & ~511
    while blob[offset:offset + 512] == bytes(512):
        offset += 512
    if any(blob[end:offset]) or not blob.startswith(b"\x28\xb5\x2f\xfd", offset):
        raise ValueError("invalid early padding or missing zstd frame")
    raw = subprocess.run(["zstd", "-qdc"], input=blob[offset:],
                         stdout=subprocess.PIPE, check=True).stdout
    records, end = parse_newc(raw)
    if any(raw[end:]):
        raise ValueError("unexpected data after main trailer")
    return blob[:offset], records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    try:
        _, records = unpack_image(parser.parse_args().image)
        for name in records:
            sys.stdout.buffer.write(name + b"\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"initramfs: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
