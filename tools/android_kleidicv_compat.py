"""Force the known ARM64 KleidiCV SVE2 dispatch gates to use NEON.

BlueStacks Air advertises SVE2 in HWCAP2 but SIGILLs when OpenCV executes
the selected implementation.  This changes only the 15 known dispatch tests
in each OpenCV 4.12 ARM64 library; it does not alter the ELF layout or size.
Unknown layouts fail the build instead of silently shipping an unsafe APK.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import struct
import tempfile

RUNTIME_TEST = 0xF27F001F  # tst x0, #0x2 (HWCAP2_SVE2)
NEON_TEST = 0xF27F03FF     # tst xzr, #0x2 (always zero)
EXPECTED_GATES = 15
WINDOW = 4


def dispatch_gates(data: bytes) -> list[int]:
    """Find supported dispatch tests in executable AArch64 ELF segments."""
    if (len(data) < 64 or data[:6] != b"\x7fELF\x02\x01"
            or struct.unpack_from("<H", data, 18)[0] != 183):
        raise ValueError("expected a 64-bit little-endian AArch64 ELF")
    phoff = struct.unpack_from("<Q", data, 32)[0]
    phsize, phcount = struct.unpack_from("<HH", data, 54)
    if phsize < 56 or phoff + phsize * phcount > len(data):
        raise ValueError("invalid ELF program headers")

    gates: list[int] = []
    for index in range(phcount):
        header = phoff + index * phsize
        segment_type, flags = struct.unpack_from("<II", data, header)
        if segment_type != 1 or not flags & 1:  # executable PT_LOAD
            continue
        offset, vaddr = struct.unpack_from("<QQ", data, header + 8)
        size = struct.unpack_from("<Q", data, header + 32)[0]
        if offset + size > len(data):
            raise ValueError("ELF segment extends past end of file")
        first = offset + (-vaddr % 4)
        last = offset + size - (WINDOW + 1) * 4
        for position in range(first, last + 1, 4):
            test = struct.unpack_from("<I", data, position)[0]
            if test not in (RUNTIME_TEST, NEON_TEST):
                continue
            for distance in range(1, WINDOW + 1):
                choice = struct.unpack_from("<I", data, position + distance * 4)[0]
                if (choice >> 21) & 0x7FF == 0x4D4 and (choice >> 10) & 3 == 0:
                    if (choice >> 12) & 0xF != 0:  # EQ must select NEON
                        raise ValueError(f"unexpected CSEL condition at 0x{position:x}")
                    gates.append(position)
                    break
    if len(gates) != EXPECTED_GATES:
        raise ValueError(f"found {len(gates)} SVE2 gates, expected {EXPECTED_GATES}; "
                         "inspect the OpenCV/KleidiCV version before updating this patch")
    return gates


def force_neon(data: bytes) -> tuple[bytes, int]:
    gates = dispatch_gates(data)
    result = bytearray(data)
    changed = 0
    for offset in gates:
        if struct.unpack_from("<I", result, offset)[0] == RUNTIME_TEST:
            struct.pack_into("<I", result, offset, NEON_TEST)
            changed += 1
    return bytes(result), changed


def verify_neon(data: bytes) -> None:
    gates = dispatch_gates(data)
    if any(struct.unpack_from("<I", data, offset)[0] != NEON_TEST for offset in gates):
        raise ValueError("SVE2 runtime dispatch remains enabled")


def patch_file(path: Path) -> int:
    original = path.read_bytes()
    patched, changed = force_neon(original)
    if not changed:
        return 0
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                     delete=False) as stream:
        temp = Path(stream.name)
        try:
            os.chmod(temp, path.stat().st_mode)
            stream.write(patched)
            stream.flush()
            os.fsync(stream.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libraries", nargs="+", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path in args.libraries:
        if args.verify:
            verify_neon(path.read_bytes())
            print(f"{path}: {EXPECTED_GATES} NEON gates verified")
        else:
            changed = patch_file(path)
            print(f"{path}: {changed}/{EXPECTED_GATES} gates changed to NEON")


if __name__ == "__main__":
    main()
