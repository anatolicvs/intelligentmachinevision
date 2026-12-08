"""Build a minimal 64-bit ELF file in memory, for the tests of glibc_audit.py (ours).

The file has only the four sections that the audit reads: the dynamic string table, the dynamic symbol
table, the version index of each symbol, and the tables of needed and of given versions.
"""

from __future__ import annotations

import struct

SHT_STRTAB = 3
SHT_DYNSYM = 11
SHT_GNU_VERDEF = 0x6FFFFFFD
SHT_GNU_VERNEED = 0x6FFFFFFE
SHT_GNU_VERSYM = 0x6FFFFFFF


def build_elf(needed=None, undefined=(), defined=(), defined_symbols=(), weak_versions=()) -> bytes:
    """Return the bytes of an ELF file.

    needed:           {"libc.so.6": ["GLIBC_2.17", "GLIBC_2.38"]}, the versions that the file needs
    undefined:        [("fmod", "GLIBC_2.38", "libc.so.6", False)], symbol, version, library, weak
    defined:          ["GLIBC_2.17", "GLIBC_2.34"], the versions that the file gives
    defined_symbols:  [("memcpy", "GLIBC_2.17")]
    weak_versions:    {("libc.so.6", "GLIBC_2.38")}, needed versions with the "weak" flag
    """
    strings = bytearray(b"\x00")

    def add(text: str) -> int:
        offset = len(strings)
        strings.extend(text.encode("ascii") + b"\x00")
        return offset

    next_index = 2
    need_index: dict[tuple[str, str], int] = {}
    verneed = bytearray()
    libraries = list((needed or {}).items())
    for position, (library, versions) in enumerate(libraries):
        last_library = position == len(libraries) - 1
        verneed += struct.pack("<HHIII", 1, len(versions), add(library), 16, 0 if last_library else 16 + 16 * len(versions))
        for number, version in enumerate(versions):
            need_index[(library, version)] = next_index
            flags = 2 if (library, version) in weak_versions else 0
            verneed += struct.pack("<IHHII", 0, flags, next_index, add(version), 0 if number == len(versions) - 1 else 16)
            next_index += 1

    def_index: dict[str, int] = {}
    verdef = bytearray()
    if defined:
        entries = [("libself.so", 1, 1)]
        for version in defined:
            def_index[version] = next_index
            entries.append((version, 0, next_index))
            next_index += 1
        for position, (name, flags, index) in enumerate(entries):
            last = position == len(entries) - 1
            verdef += struct.pack("<HHHHIII", 1, flags, index, 1, 0, 20, 0 if last else 28)
            verdef += struct.pack("<II", add(name), 0)

    dynsym = bytearray(24)          # the first symbol is the empty symbol
    versym = bytearray(struct.pack("<H", 0))
    for symbol, version, library, weak in undefined:
        bind = 2 if weak else 1
        dynsym += struct.pack("<IBBHQQ", add(symbol), (bind << 4) | 2, 0, 0, 0, 0)
        versym += struct.pack("<H", need_index[(library, version)])
    for symbol, version in defined_symbols:
        dynsym += struct.pack("<IBBHQQ", add(symbol), (1 << 4) | 2, 0, 1, 0x1000, 8)
        versym += struct.pack("<H", def_index[version])

    blobs = [
        (SHT_STRTAB, bytes(strings), 0, 0),
        (SHT_DYNSYM, bytes(dynsym), 1, 1),
        (SHT_GNU_VERSYM, bytes(versym), 2, 0),
        (SHT_GNU_VERNEED, bytes(verneed), 1, len(libraries)),
        (SHT_GNU_VERDEF, bytes(verdef), 1, len(defined) + 1 if defined else 0),
    ]
    body = bytearray()
    headers = [struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    offset = 64
    for kind, blob, link, info in blobs:
        headers.append(struct.pack("<IIQQQQIIQQ", 0, kind, 0, 0, offset, len(blob), link, info, 1, 0))
        body += blob
        offset += len(blob)
    section_offset = 64 + len(body)
    ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)       # 64-bit, little-endian
    header = ident + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, section_offset, 0, 64, 0, 0, 64, len(headers), 0)
    assert len(header) == 64
    return bytes(header) + bytes(body) + b"".join(headers)
