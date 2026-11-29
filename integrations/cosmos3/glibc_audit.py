"""Which installed wheel needs a newer C library than this node has? (ours)

Plain words: a compiled Python package is a set of shared objects (``*.so``). Each shared object
names the versioned symbols that it takes from a system library, for example ``fmod@GLIBC_2.38``
from ``libm.so.6``. The loader refuses the file when the system library does not have them.
This tool reads these names from each file of an environment and compares them with the system
libraries of the node. The result is the list of wheels that the node cannot load.

Why it exists: ``third_party/cosmos-framework/docs/setup.md:39`` asks for glibc 2.35 or newer.
The Maxwell nodes have glibc 2.34. A wheel tag does not show the problem: nine wheels of
``uv.lock`` carry the plain tag ``linux_x86_64`` (the ``cosmos-dependencies`` URLs).

    python -I integrations/cosmos3/glibc_audit.py --site /data/dust/group/it/crystalsfirst/aytac/cosmos/venv

Two kinds of finding:

* ``missing version``: the system library has no such version at all (``GLIBC_2.38`` on a 2.34
  node). The loader stops with ``version `GLIBC_2.38' not found``.
* ``missing symbol``: the version exists but not this symbol. RHEL 9 has glibc 2.34 with a few
  ``GLIBC_2.35`` symbols, so a file that needs ``GLIBC_2.35`` can load or fail. Only the symbol tells.

The tool needs the standard library only. It parses four ELF sections: ``.dynsym`` (symbols),
``.gnu.version`` (version index of each symbol), ``.gnu.version_r`` (versions that a file needs)
and ``.gnu.version_d`` (versions that a library gives).
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import mmap
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

SHT_DYNSYM = 11
SHT_GNU_VERDEF = 0x6FFFFFFD
SHT_GNU_VERNEED = 0x6FFFFFFE
SHT_GNU_VERSYM = 0x6FFFFFFF
VER_FLG_BASE = 0x1
VER_FLG_WEAK = 0x2
STB_WEAK = 2
ELF_MAGIC = b"\x7fELF"
VERSION_PATTERN = re.compile(r"^([A-Z_]+)_(\d+(?:\.\d+)*)$")
FAMILIES = ("GLIBC", "GLIBCXX", "CXXABI", "GCC")
SYSTEM_LIB_DIRS = ("/lib64", "/usr/lib64", "/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu")
SYSTEM_SYMBOL_LIBRARIES = ("libc.so.6", "ld-linux-x86-64.so.2", "libm.so.6")   # always loaded with a Python process


@dataclass
class ElfInfo:
    """The parts of one ELF file that the audit needs."""

    needed: dict[str, list[str]] = field(default_factory=dict)        # library -> version names that the file needs
    weak_versions: set[tuple[str, str]] = field(default_factory=set)  # (library, version) that the file marks as optional
    defined: list[str] = field(default_factory=list)                  # version names that the file gives
    undefined_symbols: list[tuple[str, str, str, bool]] = field(default_factory=list)  # (symbol, version, library, weak)
    defined_symbols: set[tuple[str, str]] = field(default_factory=set)                 # (symbol, version)


def version_key(text: str) -> tuple[int, ...]:
    """Turn ``"2.34"`` into ``(2, 34)`` so that 2.9 sorts before 2.34."""
    return tuple(int(part) for part in text.split("."))


def split_version(name: str) -> tuple[str, tuple[int, ...]] | None:
    """Split ``"GLIBC_2.35"`` into ``("GLIBC", (2, 35))``. Return None for a name without a number."""
    match = VERSION_PATTERN.match(name)
    if match is None:
        return None
    return match.group(1), version_key(match.group(2))


def highest(names) -> dict[str, str]:
    """Highest version for each family: ``["GLIBC_2.9", "GLIBC_2.34"]`` gives ``{"GLIBC": "2.34"}``."""
    best: dict[str, tuple[int, ...]] = {}
    for name in names:
        parsed = split_version(name)
        if parsed is None or parsed[0] not in FAMILIES:
            continue
        family, key = parsed
        if family not in best or key > best[family]:
            best[family] = key
    return {family: ".".join(str(part) for part in key) for family, key in best.items()}


def _c_string(data, table_offset: int, table_size: int, offset: int) -> str:
    start = table_offset + offset
    end = data.find(b"\x00", start, table_offset + table_size)
    if end < 0:
        end = table_offset + table_size
    return bytes(data[start:end]).decode("ascii", errors="replace")


def _sections(data) -> list[dict]:
    """Section headers of a 64-bit little-endian ELF file. An empty list for every other file."""
    if len(data) < 64 or data[:4] != ELF_MAGIC or data[4] != 2 or data[5] != 1:
        return []
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    if shoff == 0 or shentsize < 64 or shoff + shnum * shentsize > len(data):
        return []
    sections = []
    for index in range(shnum):
        _name, kind, _flags, _addr, offset, size, link, info = struct.unpack_from("<IIQQQQII", data, shoff + index * shentsize)
        if kind != 8 and offset + size > len(data):   # 8 = SHT_NOBITS, has no bytes in the file
            size = 0
        sections.append({"type": kind, "offset": offset, "size": size, "link": link, "info": info})
    return sections


def read_elf(data) -> ElfInfo:
    """Parse the version and symbol tables of one ELF file (bytes or mmap)."""
    info = ElfInfo()
    sections = _sections(data)
    need_index: dict[int, tuple[str, str]] = {}   # version index -> (version name, library)
    def_index: dict[int, str] = {}                # version index -> version name

    for section in sections:
        if section["link"] >= len(sections):
            continue
        strings = sections[section["link"]]
        base, size = section["offset"], section["size"]
        if section["type"] == SHT_GNU_VERNEED:
            offset = 0
            for _ in range(section["info"]):
                if offset + 16 > size:
                    break
                _version, count, file_name, aux, next_need = struct.unpack_from("<HHIII", data, base + offset)
                library = _c_string(data, strings["offset"], strings["size"], file_name)
                names = info.needed.setdefault(library, [])
                aux_offset = offset + aux
                for _ in range(count):
                    if aux_offset + 16 > size:
                        break
                    _hash, flags, other, name, next_aux = struct.unpack_from("<IHHII", data, base + aux_offset)
                    version = _c_string(data, strings["offset"], strings["size"], name)
                    names.append(version)
                    need_index[other & 0x7FFF] = (version, library)
                    if flags & VER_FLG_WEAK:
                        info.weak_versions.add((library, version))
                    if next_aux == 0:
                        break
                    aux_offset += next_aux
                if next_need == 0:
                    break
                offset += next_need
        elif section["type"] == SHT_GNU_VERDEF:
            offset = 0
            for _ in range(section["info"]):
                if offset + 20 > size:
                    break
                _version, flags, index, count, _hash, aux, next_def = struct.unpack_from("<HHHHIII", data, base + offset)
                if count >= 1 and offset + aux + 8 <= size:
                    name, _next_aux = struct.unpack_from("<II", data, base + offset + aux)
                    version = _c_string(data, strings["offset"], strings["size"], name)
                    if not flags & VER_FLG_BASE:   # the base entry is the name of the library itself
                        info.defined.append(version)
                        def_index[index & 0x7FFF] = version
                if next_def == 0:
                    break
                offset += next_def

    dynsym = next((s for s in sections if s["type"] == SHT_DYNSYM and s["link"] < len(sections)), None)
    versym = next((s for s in sections if s["type"] == SHT_GNU_VERSYM), None)
    if dynsym is not None and versym is not None:
        strings = sections[dynsym["link"]]
        count = min(dynsym["size"] // 24, versym["size"] // 2)
        for index in range(count):
            name, sym_info, _other, shndx = struct.unpack_from("<IBBH", data, dynsym["offset"] + index * 24)
            (raw,) = struct.unpack_from("<H", data, versym["offset"] + index * 2)
            version_index = raw & 0x7FFF
            if version_index < 2:   # 0 = local, 1 = global without a version
                continue
            if shndx == 0 and version_index in need_index:
                version, library = need_index[version_index]
                symbol = _c_string(data, strings["offset"], strings["size"], name)
                info.undefined_symbols.append((symbol, version, library, (sym_info >> 4) == STB_WEAK))
            elif shndx != 0 and version_index in def_index:
                symbol = _c_string(data, strings["offset"], strings["size"], name)
                info.defined_symbols.add((symbol, def_index[version_index]))
    return info


def read_elf_file(path: Path) -> ElfInfo | None:
    """Parse a file. Return None when it is no ELF file or when it is empty."""
    with path.open("rb") as handle:
        if handle.read(4) != ELF_MAGIC:
            return None
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return read_elf(data)


class SystemLibraries:
    """The system libraries of the node, found by file name in the library directories."""

    def __init__(self, directories=SYSTEM_LIB_DIRS):
        self.directories = [Path(d) for d in directories]
        self._cache: dict[str, ElfInfo | None] = {}

    def get(self, library: str) -> ElfInfo | None:
        if library not in self._cache:
            self._cache[library] = None
            for directory in self.directories:
                candidate = directory / library
                if candidate.is_file():
                    self._cache[library] = read_elf_file(candidate)
                    break
        return self._cache[library]

    def limits(self) -> dict[str, str]:
        """Highest version of each family in libc and libstdc++ (for the report header)."""
        names: list[str] = []
        for library in ("libc.so.6", "libm.so.6", "libstdc++.so.6", "libgcc_s.so.1"):
            found = self.get(library)
            if found is not None:
                names.extend(found.defined)
        return highest(names)


def _is_system_version(version: str) -> bool:
    """True for ``GLIBC_*``, ``GLIBCXX_*``, ``CXXABI_*`` and ``GCC_*``.

    Other names belong to libraries that a wheel brings itself. Example: ``libcudnn_cnn.so.9`` needs
    the version ``libcudnn_graph.so.9``. Maxwell has a different cuDNN build in ``/lib64`` (9.27.0, the
    wheel has 9.15.1.9), but the wheel loads its own copy first (RPATH), so the system copy does not count.
    """
    parsed = split_version(version)
    return parsed is not None and parsed[0] in FAMILIES


def check_file(info: ElfInfo, system: SystemLibraries) -> dict:
    """Compare what one file needs with what the system libraries give.

    A version must exist in the library that the file names. A symbol can be in any system library:
    the loader looks a symbol up by name and version in all loaded libraries. glibc 2.34 moved
    ``pthread_create`` from ``libpthread.so.0`` into ``libc.so.6``, and old wheels still name ``libpthread.so.0``.
    """
    missing_versions: list[str] = []
    missing_symbols: list[str] = []
    for library, versions in info.needed.items():
        provider = system.get(library)
        if provider is None:      # not a system library: a library of another wheel, with its own versions
            continue
        given = set(provider.defined)
        for version in versions:
            if not _is_system_version(version):
                continue
            if version not in given and (library, version) not in info.weak_versions:
                missing_versions.append(f"{version} ({library})")
    missing_set = {text.split(" ")[0] for text in missing_versions}
    all_symbols: set[tuple[str, str]] = set()
    for library in (*info.needed, *SYSTEM_SYMBOL_LIBRARIES):
        provider = system.get(library)
        if provider is not None:
            all_symbols |= provider.defined_symbols
    for symbol, version, library, weak in info.undefined_symbols:
        if system.get(library) is None or weak or version in missing_set or not _is_system_version(version):
            continue
        if (symbol, version) not in all_symbols:
            missing_symbols.append(f"{symbol}@{version} ({library})")
    flat = [version for versions in info.needed.values() for version in versions]
    return {"needs": highest(flat), "missing_versions": sorted(set(missing_versions)), "missing_symbols": sorted(set(missing_symbols))}


def site_packages(root: Path) -> list[Path]:
    """The ``site-packages`` directories of an environment, or ``root`` itself."""
    found = sorted(root.glob("lib/python3*/site-packages"))
    return found or [root]


def audit(site: Path, system: SystemLibraries) -> list[dict]:
    """One row for each shared object of the environment, with the name of its wheel."""
    rows = []
    seen: set[Path] = set()
    for directory in site_packages(site):
        owners: dict[Path, str] = {}
        for dist in metadata.distributions(path=[str(directory)]):
            label = f"{dist.metadata['Name']} {dist.version}"
            for file in dist.files or []:
                if ".so" in file.name:
                    owners[(directory / file).resolve()] = label
        for path in sorted(directory.rglob("*.so*")):
            resolved = path.resolve()
            if resolved in seen or not resolved.is_file() or resolved.stat().st_size < 64:
                continue
            seen.add(resolved)
            info = read_elf_file(resolved)
            if info is None:
                continue
            row = check_file(info, system)
            row["file"] = str(path.relative_to(directory))
            row["wheel"] = owners.get(resolved, "(no RECORD entry)")
            rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict[str, dict]:
    """Group the rows by wheel: highest need for each family and the files that the node cannot load."""
    wheels: dict[str, dict] = {}
    for row in rows:
        entry = wheels.setdefault(row["wheel"], {"files": 0, "needs": {}, "blocked_files": []})
        entry["files"] += 1
        for family, version in row["needs"].items():
            if family not in entry["needs"] or version_key(version) > version_key(entry["needs"][family]):
                entry["needs"][family] = version
        if row["missing_versions"] or row["missing_symbols"]:
            entry["blocked_files"].append({
                "file": row["file"],
                "missing_versions": row["missing_versions"],
                "missing_symbols": row["missing_symbols"],
            })
    return wheels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--site", type=Path, required=True, help="environment root or a site-packages directory")
    parser.add_argument("--system-lib-dir", action="append", default=None, help="system library directory (repeatable). Default: /lib64 and three more")
    parser.add_argument("--json", type=Path, default=None, help="write the full result to this file")
    args = parser.parse_args(argv)

    system = SystemLibraries(args.system_lib_dir or SYSTEM_LIB_DIRS)
    rows = audit(args.site, system)
    wheels = summarize(rows)
    blocked = {name: entry for name, entry in wheels.items() if entry["blocked_files"]}

    print(f"[glibc_audit] system libraries give up to: {system.limits()}")
    print(f"[glibc_audit] {len(rows)} shared objects in {len(wheels)} wheels; {len(blocked)} wheels have a file that this node cannot load")
    top = sorted(wheels.items(), key=lambda item: version_key(item[1]["needs"].get("GLIBC", "0")), reverse=True)[:10]
    for name, entry in top:
        print(f"[glibc_audit]   {name:45s} files {entry['files']:4d}  needs {entry['needs']}")
    for name, entry in sorted(blocked.items()):
        print(f"[glibc_audit] BLOCKED {name}: {len(entry['blocked_files'])} of {entry['files']} files")
        for item in entry["blocked_files"][:4]:
            detail = item["missing_versions"] + item["missing_symbols"][:6]
            print(f"[glibc_audit]     {item['file']}: {', '.join(detail)}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"system": system.limits(), "wheels": wheels, "blocked": sorted(blocked)}, indent=2) + "\n")
        print(f"[glibc_audit] wrote {args.json}")
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
