# SPDX-License-Identifier: MIT
import contextlib
import io
import json
import sys
import unittest
from unittest.mock import patch

import resident_workloads as client


class ResidentSchedule(unittest.TestCase):
    def schedule(self, *flags):
        prompt = list(range(512))
        inputs = {k: [42, 43] for k in client.tasks}
        args = ['probe', '--port', '1', '--pid', '2', '--model', 'test',
                '--prompt', 'prompt', '--inputs', 'tasks', *flags]
        with patch.object(sys, 'argv', args), patch.object(
            client.Path, 'read_bytes', side_effect=[
                json.dumps([prompt]).encode(), json.dumps(inputs).encode()]
        ), patch('hashlib.sha256') as sha, patch.object(
            client, 'measure', return_value={}
        ) as measure, contextlib.redirect_stdout(io.StringIO()):
            sha.return_value.hexdigest.return_value = (
                '0741f361b9d90549d5c21869b12d7e3d2c72d92822aa8723ac417578f398d079')
            client.main()
        return measure.call_args_list

    def test_existing_schedule(self):
        calls = self.schedule()
        self.assertEqual(len(calls), 12)
        self.assertFalse(any(c.kwargs.get('batch_tail') for c in calls))

    def test_auto(self):
        calls = self.schedule('--auto-tail')
        self.assertEqual(len(calls), 12)
        self.assertTrue(all(c.kwargs['batch_tail'] == 'auto' for c in calls))

    def test_pairs(self):
        calls = self.schedule('--compare-tails')
        self.assertEqual(len(calls), 28)
        self.assertEqual([c.args[3] for c in calls if c.args[3].startswith('shell')],
                         ['shell-1-0', 'shell-1-1', 'shell-2-1', 'shell-2-0',
                          'shell-3-0', 'shell-3-1'])
        for a, b in zip(calls[1:-1:2], calls[2:-1:2]):
            self.assertEqual(a.args[4:], b.args[4:])
            self.assertNotEqual(a.kwargs['batch_tail'], b.kwargs['batch_tail'])
        for c, n in zip(calls[3:9:2], [127, 128, 129]):
            self.assertEqual(c.args[4:], (list(range(n)), 8))
