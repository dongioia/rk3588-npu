# SPDX-License-Identifier: MIT
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path


class Launcher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.binary = root / 'fake server'
        self.model = root / 'model with spaces $HOME'
        self.model.mkdir()
        self.binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\nexit 23\n')
        self.binary.chmod(0o700)

    def invoke(self, *args):
        return subprocess.run([sys.executable, '-IB', Path(__file__).with_name('run_server.py'),
                               '--binary', self.binary, '--model', self.model, *args],
                              capture_output=True, text=True, timeout=5)

    def test_exact_arguments_and_status(self):
        result = self.invoke('--port', '8123')
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertEqual(result.stdout.splitlines(),
                         ['--model', str(self.model), 'serve', '--host', '127.0.0.1', '--port', '8123'])

    def test_reads_the_token_table_and_starts_without_it(self):
        index = self.model / 'model.safetensors.index.json'
        self.assertIn('token table not read ahead', self.invoke().stderr)
        index.write_text('{"weight_map": {"a.embed_tokens.weight": "one.safetensors", "b": "absent.safetensors"}}')
        result = self.invoke()
        self.assertIn('FileNotFoundError', result.stderr)
        self.assertEqual(result.returncode, 23)
        (self.model / 'one.safetensors').write_bytes(bytes(5 << 20))
        result = self.invoke()
        self.assertEqual((result.returncode, result.stderr), (23, ''))

    def test_invalid_port(self):
        for port in ['-1', '0', '65536', 'abc']:
            with self.subTest(port=port):
                self.assertEqual(self.invoke('--port', port).returncode, 2)

    def test_cannot_override_bind(self):
        self.assertEqual(self.invoke('--host', '0.0.0.0').returncode, 2)

    def test_existing_tuning_cache(self):
        cache = self.model.parent / 'tuning profiles'
        self.assertEqual(self.invoke('--tune-cache', cache).returncode, 2)
        cache.mkdir()
        result = self.invoke('--tune-cache', cache)
        self.assertEqual(result.returncode, 23)
        self.assertEqual(result.stdout.splitlines(),
                         ['--model', str(self.model), '--tune-cache', str(cache),
                          'serve', '--host', '127.0.0.1', '--port', '8080'])

    def test_one_mtp_token(self):
        self.binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@" "$N4I_FP16$N4J_M2$N4O_FP16_FRAME$N4P_W4_PIN$N4Q_DIRECT_WAIT"\nexit 23\n')
        plain = self.invoke('--draft', '0')
        self.assertNotIn('--spec-type', plain.stdout)
        self.assertEqual(plain.stdout.splitlines()[-1], '')
        result = self.invoke('--draft', '1')
        self.assertEqual(result.stdout.splitlines(),
                         ['--model', str(self.model), '--spec-type', 'draft-mtp', '--spec-draft-n-max', '1',
                          'serve', '--host', '127.0.0.1', '--port', '8080', 'BB111'])
        self.assertEqual(self.invoke('--draft', '2').returncode, 2)

    def test_prefill_defaults_can_be_turned_off(self):
        self.binary.write_text('#!/bin/sh\nprintf "%s\\n" "$R05_PARTIAL_VIEWS$R05_FINAL_VIEWS$R05_W8_RESIDENT"\nexit 23\n')
        names = ('R05_PARTIAL_VIEWS', 'R05_FINAL_VIEWS', 'R05_W8_RESIDENT')
        with unittest.mock.patch.dict(os.environ):
            for name in names:
                os.environ.pop(name, None)
            self.assertEqual(self.invoke().stdout, '11rocket\n')
            for name in names:
                os.environ[name] = '0'
            self.assertEqual(self.invoke().stdout, '000\n')

    def test_incomplete_cpu_pair(self):
        self.assertEqual(self.invoke('--cpu-model', self.model).returncode, 2)
        self.assertEqual(self.invoke('--cpu-binary', self.binary).returncode, 2)

    @unittest.skipIf(Path('/dev/accel/accel0').exists(), 'requires absent accelerator')
    def test_cpu_on_missing_device(self):
        weights = self.model / 'file.gguf'
        weights.write_bytes(b'GGUF')
        result = self.invoke('--cpu-binary', self.binary, '--cpu-model', weights)
        self.assertEqual(result.returncode, 23)
        self.assertIn('127.0.0.1', result.stdout)
        self.assertIn('--n-gpu-layers\n0\n', result.stdout)
        self.assertIn(str(weights), result.stdout)
