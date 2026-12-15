"""Repack the module subtree in a verified early-newc + zstd image, offline."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import struct
import subprocess
import tempfile

from read_initramfs import unpack_image, parse_newc
from check_initramfs_modules import check_image, check_module

ROOT = b'usr/lib/modules/'
INDEXES = {b'modules.' + s for s in (b'alias.bin', b'builtin.alias.bin',
           b'builtin.bin', b'dep.bin', b'devname', b'softdep', b'symbols.bin')}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(fields, name, data):
    fields = list(fields)
    fields[6], fields[11] = len(data), len(name) + 1
    require(all(0 <= x <= 0xffffffff for x in fields), 'newc field overflow')
    header = b'070701' + b''.join(b'%08x' % i for i in fields) + name + b'\0'
    return header + bytes(-len(header) % 4) + data + bytes(-len(data) % 4)


def layout(image):
    early, records = unpack_image(image)
    require(not any(n.startswith(ROOT) for n in parse_newc(early)[0]), 'early modules')
    releases = {n[len(ROOT):].split(b'/')[0] for n in records if n.startswith(ROOT) and n != ROOT}
    require(len(releases) == 1, 'expected a single module release')
    old = releases.pop()
    require(re.fullmatch(rb'[A-Za-z0-9][A-Za-z0-9._+-]*', old), 'bad source release')
    check_image(image, old)
    require(stat.S_ISREG(records[b'init'][0][1]) and records[b'init'][0][1] & 0o111,
            'missing executable init')
    for binary in (b'usr/bin/busybox', b'usr/bin/mount'):
        data = records[binary][1]
        require(data[:6] == b'\x7fELF\x02\x01' and data[18:20] == b'\xb7\0', 'userspace architecture')
    return early, records, old


def selected(records, old):
    prefix = ROOT + old + b'/'
    names = [n[len(prefix):] for n in records if n.startswith(prefix) and n.endswith(b'.ko')]
    for name in names:
        require(name.startswith(b'kernel/') and not set(name.split(b'/')) & {b'.', b'..', b''},
                'invalid module path')
    return names


def assemble(image, release, assets, destination):
    """Assets maps release-relative byte paths to payloads from a single depmod run."""
    require(re.fullmatch(rb'[A-Za-z0-9][A-Za-z0-9._+-]*', release), 'bad target release')
    early, records, old = layout(image)
    names = selected(records, old)
    require(set(assets) == set(names) | INDEXES, 'module/index inventory mismatch')
    for name in names:
        check_module(name.decode(), assets[name], release)
    for name in INDEXES:
        if name.endswith(b'.bin'):
            require(assets[name][:4] == bytes.fromhex('b007f457'), 'bad binary index '+str(name))
    for name in names:
        require(name in assets[b'modules.dep.bin'], 'module absent from depmod index '+str(name))
    original = ROOT + old + b'/'
    updated = ROOT + release + b'/'
    chunks, expected = [], {}
    for name, (fields, data, raw) in records.items():
        new = name
        if name == original[:-1] or name.startswith(original):
            rel = name[len(original):]
            new = updated[:-1] + name[len(original)-1:]
            if stat.S_ISREG(fields[1]):
                require(fields[4] in (0, 1) and rel in assets, 'unsupported module record')
                data = assets[rel]
            else:
                require(stat.S_ISDIR(fields[1]) and not data, 'unexpected entry type')
            raw = encode(fields, new, data)
        require(new not in expected, 'duplicate output')
        expected[new] = (raw, data)
        chunks.append(raw)
    main = b''.join(chunks)
    packed = subprocess.run(['zstd','-q','-T1','-c'], input=main+bytes(-len(main)%512),
                            stdout=subprocess.PIPE, check=True).stdout
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/'verified.img'
        stage.write_bytes(early + packed)
        prefix, rebuilt = unpack_image(stage)
        require(early == prefix and list(rebuilt) == list(expected), 'archive layout changed')
        for n, (_, data, raw) in rebuilt.items():
            require((raw,data) == expected[n], 'read-back mismatch '+str(n))
        require(check_image(stage, release) == [updated+n for n in names], 'wrong module order')
        destination.hardlink_to(stage)
    return dict(release=release.decode(), previous=old.decode(), modules=len(names),
                records=len(records), preserved=sum(not n.startswith(original) for n in records),
                initramfs_bytes=destination.stat().st_size, initramfs_sha256=sha(destination.read_bytes()))


def build(image, bundle, receipt, output):
    pins = dict(re.findall(r'^([a-z0-9_]+)=(\S+)$',receipt.read_text(),re.M))
    release = pins['release']
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._+-]*', release), 'bad pinned release')
    for key, name in [('image','Image'),('dtb','board.dtb'),('config','config'),
                      ('modules_manifest','modules-manifest.sha256')]:
        require(sha((bundle/name).read_bytes()) == pins[key+'_sha256'], 'pin mismatch '+name)
    config = set((bundle/'config').read_text().splitlines())
    for flag in 'BLK_DEV_INITRD RD_ZSTD DEVTMPFS MODULES BTRFS_FS BLK_DEV_NVME NVME_CORE PCIE_ROCKCHIP_DW_HOST PHY_ROCKCHIP_SNPS_PCIE3'.split():
        require('CONFIG_'+flag+'=y' in config, 'boot prerequisite '+flag)
    require(('Linux version '+release+' ').encode() in (bundle/'Image').read_bytes(), 'wrong Image release')
    dtb=(bundle/'board.dtb').read_bytes()
    require(struct.unpack_from('>II',dtb)==(0xd00dfeed,len(dtb)), 'wrong DTB header')
    manifest = {}
    for line in (bundle/'modules-manifest.sha256').read_bytes().splitlines():
        digest, name = line.split(b'  ',1)
        require(name not in manifest and re.fullmatch(b'[0-9a-f]{64}',digest), 'bad manifest')
        manifest[name] = digest.decode()
    require(len(manifest)==int(pins['modules_count']), 'module count')
    prefix = 'lib/modules/'+release+'/'
    tree = bundle/prefix
    _, records, old = layout(image)
    names = set(selected(records,old))
    def dependencies(path):
        result = {}
        for line in path.read_bytes().splitlines():
            key, value = line.split(b':', 1)
            require(key not in result, 'duplicate dependency entry')
            result[key] = set(value.split())
        return result

    deps = dependencies(tree / 'modules.dep')
    full = dependencies(bundle / 'modules-full.dep')
    require({prefix.encode()+path for path in full} == set(manifest), 'full dependency inventory')
    require(set(deps) == names and all(v <= names and full[k] == v for k, v in deps.items()),
            'dependency closure vs full build')
    assets = {name:(tree/name.decode()).read_bytes() for name in names|INDEXES}
    for name in names:
        require(sha(assets[name])==manifest[prefix.encode()+name], 'module hash '+str(name))
    result=assemble(image,release.encode(),assets,output)
    result.update({k:v for k,v in pins.items() if k.endswith('_sha256')})
    result.update(template_sha256=sha(image.read_bytes()),boot_tested=False)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('image','bundle','receipt','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    print(json.dumps(build(**vars(args)),sort_keys=True,indent=2))
