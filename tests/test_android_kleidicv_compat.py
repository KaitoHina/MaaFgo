"""Guard the binary compatibility patch against changed ELF layouts."""

import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from android_kleidicv_compat import (  # noqa: E402
    EXPECTED_GATES, NEON_TEST, RUNTIME_TEST, force_neon, verify_neon,
)


def elf_with_gates(count=EXPECTED_GATES, condition=0):
    data = bytearray(0x100 + count * 24)
    data[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<H", data, 18, 183)  # AArch64
    struct.pack_into("<Q", data, 32, 0x40)  # program headers
    struct.pack_into("<HH", data, 54, 56, 1)
    struct.pack_into("<IIQQQQ", data, 0x40, 1, 5, 0x100, 0x100, 0, count * 24)
    for index in range(count):
        offset = 0x100 + index * 24
        struct.pack_into("<IIIII", data, offset, RUNTIME_TEST, 0xF940ED08,
                         0xF947C929, 0x9A880128 | (condition << 12), 0x90001189)
    return bytes(data)


class KleidiCVCompatTest(unittest.TestCase):
    def test_patches_all_gates_without_changing_other_bytes(self):
        source = elf_with_gates()
        patched, changed = force_neon(source)
        self.assertEqual(changed, EXPECTED_GATES)
        self.assertEqual(len(patched), len(source))
        verify_neon(patched)
        self.assertEqual(force_neon(patched), (patched, 0))
        self.assertEqual(patched.replace(struct.pack("<I", NEON_TEST),
                                         struct.pack("<I", RUNTIME_TEST)), source)

    def test_refuses_changed_gate_count_or_condition(self):
        with self.assertRaisesRegex(ValueError, "expected 15"):
            force_neon(elf_with_gates(14))
        with self.assertRaisesRegex(ValueError, "unexpected CSEL"):
            force_neon(elf_with_gates(condition=1))
        with self.assertRaisesRegex(ValueError, "AArch64 ELF"):
            force_neon(b"not an ELF")


if __name__ == "__main__":
    unittest.main()
