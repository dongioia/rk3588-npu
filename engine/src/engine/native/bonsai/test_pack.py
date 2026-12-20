# SPDX-License-Identifier: AGPL-3.0-only
"""The fixed masks operate independently on four identical 32-bit lanes."""
import unittest

def transpose(u):
    for shift,mask in ((6,0x00cc00cc),(12,0x0000f0f0)):
        x=(u^(u>>shift))&mask
        u^=x^(x<<shift)
    return u

class Pack(unittest.TestCase):
    def test_positions(self):
        for pos in range(64):
            for code in range(4):
                src=(code<<(2*pos)).to_bytes(16,'little')
                result=b''.join(transpose(int.from_bytes(src[j::4],'little')).to_bytes(4,'little') for j in range(4))
                self.assertEqual(int.from_bytes(result,'little'),code<<(8*(pos%16)+2*(pos//16)))

if __name__=='__main__':
    unittest.main()
