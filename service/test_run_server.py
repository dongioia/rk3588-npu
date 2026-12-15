# SPDX-License-Identifier: MIT
import subprocess
import sys
import tempfile
import unittest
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
