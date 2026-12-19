#!/usr/bin/env python3
"""Read-only preflight for Fable-style CUDA splits. Emits supplemental symbol names on stdout."""

import argparse
import hashlib
from pathlib import Path
import re
import sys


def ensure(b, text):
    if not b:
        raise ValueError(text)


def text(path):
    ensure(path.is_file() and not path.is_symlink(), f"Missing or symlinked input {path}")
    return path.read_text(errors="replace")


def names(path):
    lines = text(path).split()
    ensure(all(re.fullmatch(r"_Z[A-Za-z_0-9]+", s) for s in lines), f"Invalid symbol list {path}")
    return set(lines)


def registered(p):
    data = text(p)
    raw = re.findall(r"__cudaRegisterEntry\([^;]*?,\s*(_Z[A-Za-z0-9_]+),\s*\(?-?\d+\)?\);", data)
    n = data.count("__cudaRegisterEntry(")
    ensure(raw and len(raw) <= n <= len(raw) + 1, f"Registration format mismatch {len(raw)} of {n}")
    if len(raw) < n:
        ensure(";" not in data.rsplit("__cudaRegisterEntry(", 1)[-1], "Malformed registration")
        print(
            "Front end ends inside one registration. The global-reference scan still applies.",
            file=sys.stderr,
        )
    return set(raw)


def inventory(root):
    folder = root / ".sp"
    parts = sorted(folder.glob("part*.syms"))
    count = len(parts) - 1
    ensure(
        0 < count <= 256 and {p.name for p in parts} == {f"part{k}.syms" for k in range(count + 1)},
        "Missing split parts",
    )
    owned = [names(folder / f"part{k}.syms") for k in range(count + 1)]
    templates = set.union(*owned)
    ensure(len(templates) == sum(map(len, owned)), "Template assigned to multiple parts")
    allregs = registered(folder / "stub.c")
    ensure(templates <= allregs, "Part symbols disagree with front-end registrations")
    pins = names(root / ".sp-pin")
    ensure(pins & templates == owned[0], "Main object does not contain exactly the active pins")
    return folder, owned, templates, allregs, pins


def preflight(root, stub, include):
    folder, owners, templates, known, pins = inventory(root)
    ensure(not text(folder / "newpin").strip(), "The reference split has unresolved pins")
    ensure(
        (root / "cf-af3-sp").is_file() and (root / "cf-af3-sp").stat().st_size > 0,
        "Reference split is incomplete",
    )
    current = registered(stub)
    safe_previously = templates - owners[0]
    extra = (current - known) - pins
    print(
        f"{len(current)} registrations. {len(pins)} old pins. {len(safe_previously & current)} previous side entries. {len(extra)} new names to pin conservatively.",
        file=sys.stderr,
    )
    print(
        "New non-template names are harmless. Keep the final scan for changed kernels with the same name.",
        file=sys.stderr,
    )
    return (extra | pins) if include else extra


def audit(root, stage):
    folder, owners, templates, current, pins = inventory(root)
    parts = len(owners) - 1
    if stage == "final":
        ensure(not text(folder / "newpin").strip(), "Unresolved pins")
        ensure(not list(folder.glob("*.glfail")), "At least one device-global scan failed")
        for i, kernels in enumerate(owners):
            obj = folder / f"p{i}.o"
            ensure(obj.is_file() and obj.stat().st_size > 0, f"Missing object {i}")
            if i:
                gl = text(folder / f"p{i}.gl")
                size = re.findall(r"(?m)^#functions (\d+)$", gl)
                ensure(len(size) == 1 and int(size[0]) >= len(kernels), f"Bad disassembly inventory {i}")
                ensure(not (kernels & set(gl.splitlines())), f"Live reference outside main in {i}")
        binary = root / "cf-af3-sp"
        ensure(
            binary.is_file() and not binary.is_symlink() and binary.stat().st_size > 0, "Missing executable"
        )
        print("SHA256", hashlib.sha256(binary.read_bytes()).hexdigest(), binary.name)
    print(
        f"{stage} checked {len(current)} front-end names, {len(templates)} template assignments, {len(owners[0])} live pins in {len(pins)} list entries, {parts} side parts"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Previous complete split when seeding or the split to inspect"
    )
    parser.add_argument(
        "--stub", type=Path, help="New stub.c from front end. Print additional names, one per line."
    )
    parser.add_argument(
        "--include-existing", action="store_true", help="Include all previous pins with the new names"
    )
    parser.add_argument(
        "--stage",
        choices=["front", "final"],
        help="Check the assignment or the completed scan and print a summary.",
    )
    a = parser.parse_args()
    if bool(a.stub) == bool(a.stage) or (a.include_existing and not a.stub):
        parser.error("Choose either --stub or --stage. --include-existing needs --stub.")
    try:
        if a.stage:
            audit(a.root, a.stage)
        else:
            for name in sorted(preflight(a.root, a.stub, a.include_existing)):
                print(name)
    except (OSError, ValueError) as e:
        print("Split check failed.", e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
