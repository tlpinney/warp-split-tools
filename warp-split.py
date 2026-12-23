#!/usr/bin/env python3
"""Build a fresh Hopper CUDA split from trusted local sources. Never runs the target.

Options added over stock warp-split.py:
  1. --pin-file <path>: seed mangled c[0x4] kernel names on cold builds (skips Pass 1 when complete).
  2. --balance: deterministic sorted-declaration round-robin assignment (persisted in .sp/layout).
  3. Reuses unchanged side parts on Pass 2+ by default (--no-reuse-unchanged disables).
  4. Parallel nm + objcopy symbol localization and optional --linker {gold,lld,bfd}.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import time
import threading
import zlib

HERE = Path(__file__).resolve().parent
pins = runpy.run_path(str(HERE / "warp-pins.py"))
stage = runpy.run_path(str(HERE / "warp-stage.py"))
ensure = pins["ensure"]


def split_args(args):
    result, start, depth = [], 0, 0
    for i, c in enumerate(args):
        depth += (c in "<(") - (c in ">)")
        if c == "," and not depth:
            result.append(args[start:i].strip())
            start = i + 1
    if args[start:].strip():
        result.append(args[start:].strip())
    return result


def assign(stub, out, n, keep, balance=False):
    """Fable's extern-template partition. Keep CUDA's by-value const attribute."""
    ready, recovered = pins["entries"](stub)
    if recovered:
        print(f"Recovered {len(recovered)} buffered registrations from launch wrappers", flush=True)
    matches = ready + recovered
    names = [entry[2] for entry in matches]
    plain = sp.run(
        ["c++filt"], input="\n".join(names) + "\n", check=True, capture_output=True, text=True
    ).stdout.splitlines()
    ensure(len(plain) == len(names), "Demangler count differs")
    raw_rows = []
    seen = set()
    for (sig, _, name), desc in zip(matches, plain):
        if name in seen:
            continue
        seen.add(name)
        m = re.fullmatch(r"void ([^(]*<.*>)\((.*)\)", desc)
        if not m:
            continue
        args, original = split_args(m[2]), split_args(sig)
        if len(args) != len(original):
            continue
        ps = [
            ("const __grid_constant__ " if s.startswith("const ") and "*" not in s and "&" not in s else "")
            + p
            for p, s in zip(args, original)
        ]
        decl = "extern template __global__ void " + m[1] + "(" + ", ".join(ps) + ");\n"
        raw_rows.append((decl, name))
    ensure(raw_rows, "No template declarations")
    raw_rows.sort(key=lambda t: t[0])

    rows = []
    if balance:
        # Deal sorted declarations round-robin across 1..n using their fixed sorted index
        # so heavy kernel families spread evenly AND moving a kernel into keep on Pass 2
        # never shifts the owner of any unaffected side part.
        for idx, (decl, name) in enumerate(raw_rows):
            owner = 0 if name in keep else 1 + (idx % n)
            rows.append((decl, name, owner))
    else:
        for decl, name in raw_rows:
            owner = 0 if name in keep else 1 + zlib.crc32(name.encode()) % n
            rows.append((decl, name, owner))

    for idx in range(n + 1):
        (out / f"part{idx}.inc").write_text("".join(d for d, _, owner in rows if owner != idx))
        (out / f"part{idx}.syms").write_text("".join(v + "\n" for _, v, owner in rows if owner == idx))
    print(
        len(names),
        "registrations,",
        len(rows),
        "template declarations,",
        sum(not owner for _, _, owner in rows),
        "assigned to main",
        flush=True,
    )


def detect_balance(folder, explicit_balance=False):
    """Auto-detect persisted assignment layout for --replay, defaulting legacy splits to crc32."""
    layout_path = folder / "layout"
    if layout_path.is_file():
        layout = layout_path.read_text().strip()
        ensure(layout in ("rr-v1", "crc32-v1"), f"Unsupported split layout {layout!r}")
        stored = layout == "rr-v1"
        if explicit_balance and not stored:
            raise ValueError(f"--balance disagrees with stored split layout {layout!r}")
        return stored
    return explicit_balance


def replay(root, balance=False):
    root = root.resolve(strict=True)
    folder, owners, _, _, keep = pins["inventory"](root)
    use_balance = detect_balance(folder, explicit_balance=balance)
    with tempfile.TemporaryDirectory(prefix="warp-assignment-") as tmp:
        out = Path(tmp)
        assign(folder / "stub.c", out, len(owners) - 1, keep, balance=use_balance)
        generated = list(out.iterdir())
        for part in generated:
            ensure(part.read_bytes() == (folder / part.name).read_bytes(), "Mismatch in " + part.name)
        print(len(generated), "partition files match")
    pins["audit"](root, "final")


def prepare(src, root, previous):
    src = src.resolve(strict=True)
    ensure(
        re.fullmatch(r"/[0-9A-Za-z_./+-]+", str(root)) and root.name not in ("", ".", ".."),
        "Use a simple absolute slot path",
    )
    ensure(not os.path.lexists(root) and src not in root.parents, "Need a new slot outside the source")
    if previous:
        pins["audit"](previous, "final")
        stage["stage"](previous, src, root)
        return
    initial = stage["snapshot"](src)
    root.mkdir(mode=0o700)
    for name, data in initial.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
    ensure(stage["snapshot"](root) == initial == stage["snapshot"](src), "Source changed during copy")
    host = root / stage["HOST"]
    sp.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-c",
            str(host.with_suffix(".cpp")),
            "-o",
            str(host),
        ],
        check=True,
    )
    print(
        len(initial), "source files, host SHA256", hashlib.sha256(host.read_bytes()).hexdigest(), flush=True
    )


def run(cmd, cwd, log):
    with log.open("wb") as stream:
        r = sp.run(cmd, cwd=cwd, stdout=stream, stderr=sp.STDOUT)
    ensure(r.returncode == 0, f"{cmd[0]} returned {r.returncode}. See {log}")


@contextmanager
def compiler(cmd, cwd, log):
    """Stop only the compiler session that this invocation starts."""
    with log.open("wb") as stream:
        proc = sp.Popen(cmd, cwd=cwd, start_new_session=True, stdout=stream, stderr=sp.STDOUT)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                proc.wait()


def frontend(work, flags, folder, poll_interval=1.0, stable_polls=4):
    fe = folder / "fe"
    fe.mkdir()
    cmd = [*flags, "--keep", "--keep-dir", str(fe), "-c", "src/af3.cu", "-o", str(fe / "x.o")]
    stub = fe / "af3.cudafe1.stub.c"
    gpu = fe / "af3.cudafe1.gpu"
    prev = None
    same = 0
    with compiler(cmd, work, folder / "fe.log") as proc:
        while proc.poll() is None:
            if stub.is_file() and gpu.is_file():
                sizes = (stub.stat().st_size, gpu.stat().st_size)
                same = same + 1 if sizes == prev and min(sizes) > 0 else 0
                prev = sizes
                if same >= stable_polls:
                    break
            time.sleep(poll_interval)
        ensure(proc.poll() in (None, 0), "Front end failed. See " + str(folder / "fe.log"))
        shutil.copyfile(stub, folder / "stub.c")
    pins["registered"](folder / "stub.c")


def scan(folder, i):
    raw = folder / f"p{i}.raw.o"
    refs = set()
    count = 0
    current = None
    with (
        (folder / f"p{i}.sasserr").open("wb") as log,
        sp.Popen(["cuobjdump", "-sass", str(raw)], stdout=sp.PIPE, stderr=log) as proc,
    ):
        for line in proc.stdout:
            if b"Function :" in line:
                current = line.split()[2].rstrip(b":").decode()
                count += 1
            if b"c[0x4]" in line:
                ensure(current, "Unattributed device-global reference")
                refs.add(current)
        ensure(proc.wait() == 0 and count > 0, f"Failed disassembly scan of part {i}")
    (folder / f"p{i}.gl").write_text(f"#functions {count}\n" + "".join(k + "\n" for k in sorted(refs)))
    return refs & pins["names"](folder / f"part{i}.syms")


def checked_overlap(work, flags, folder, previous, n, compile_part, build_extra, workers, balance=False):
    """Compile with the old assignments while independently producing new ones."""
    old = previous / ".sp" / "stub.c"
    stub = folder / "stub.c"
    keep = pins["names"](previous / ".sp-pin")
    assign(old, folder, n, keep, balance=balance)
    stop = threading.Event()
    started = time.monotonic()

    def validate():
        try:
            frontend(work, flags, folder)
            current = pins["preflight"](previous, stub, True)
            with tempfile.TemporaryDirectory(dir=folder, prefix="validate-") as path:
                expected = Path(path)
                assign(stub, expected, n, current, balance=balance)
                same = pins["registered"](old) == pins["registered"](stub)
                for i in range(n + 1):
                    for suffix in ("inc", "syms"):
                        name = f"part{i}.{suffix}"
                        if (expected / name).read_bytes() != (folder / name).read_bytes():
                            same = False
            if not same:
                stop.set()
            return current, same
        except BaseException:
            stop.set()
            raise

    def auxiliary():
        try:
            build_extra()
        except BaseException:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        front = pool.submit(validate)
        pair = pool.submit(auxiliary)
        parts = []
        if workers > 1:
            parts = [pool.submit(compile_part, i, stop) for i in range(n + 1)]
        try:
            current, same = front.result()
            pair.result()
            elapsed = time.monotonic() - started
            if same:
                print(
                    f"Overlapped inventory verified after {elapsed:.1f} s, {2 * (n + 1)} files match",
                    flush=True,
                )
                for part in parts:
                    part.result()
                return current, bool(parts)
            print(f"Assignment changed after {elapsed:.1f} s, discarding provisional objects", flush=True)
        finally:
            stop.set()
    retired = folder / "discarded"
    retired.mkdir()
    for i in range(n + 1):
        for suffix in ("raw.o", "log", "csv"):
            old_file = folder / f"p{i}.{suffix}"
            if old_file.exists():
                old_file.rename(retired / old_file.name)
    return current, False


def split_build(
    src,
    root,
    previous,
    n,
    overlap=False,
    *,
    jobs=None,
    nvcc_threads=0,
    split_compile=4,
    balance=False,
    reuse_unchanged=True,
    linker=None,
    pin_file=None,
):
    workers = n + 3 if jobs is None else min(jobs, n + 3)
    ensure(workers >= 1, "Use at least one worker")
    ensure(nvcc_threads >= 0 and split_compile >= 0, "CUDA compiler thread counts cannot be negative")
    nvcc = shutil.which("nvcc")
    ensure(
        nvcc and shutil.which("cuobjdump") and shutil.which("objcopy"),
        "Put the CUDA toolkit and binutils on PATH",
    )
    ensure(
        not any(os.environ.get(k) for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")),
        "Clear implicit nvcc flags first",
    )
    nvcc = Path(nvcc).resolve()
    target = ["-gencode", "arch=compute_90a,code=sm_90a"]
    base = [
        str(nvcc),
        "-O1",
        "-std=c++17",
        "--threads",
        str(nvcc_threads),
        *target,
        "--split-compile",
        str(split_compile),
        "--default-stream",
        "per-thread",
        "--use_fast_math",
        "-I" + str(nvcc.parent.parent / "extras/CUPTI/include"),
    ]
    flags = base.copy()
    if "--static-global-template-stub" in sp.check_output([nvcc, "--help"], text=True):
        flags.append("-static-global-template-stub=false")
    flags += ["-diag-suppress", "20279"]
    prepare(src, root, previous)
    start = time.monotonic()
    work = root / "af3"
    folder = root / ".sp"
    folder.mkdir()
    (folder / "layout").write_text("rr-v1\n" if balance else "crc32-v1\n")
    wrapper = folder / "af3_sp.cu"
    wrapper.write_text(f'#include "{root}/af3/src/af3.cu"\n#include SP_LIST\n')
    pair = folder / "fp8pair.o"
    ids = list(range(n + 1))

    def compile_part(i, stop=None):
        inc = folder / f"part{i}.inc"
        cmd = [
            *flags,
            "--time",
            str(folder / f"p{i}.csv"),
            "-I" + str(work / "src"),
            f'-DSP_LIST="{inc}"',
            "-c",
            str(wrapper),
            "-o",
            str(folder / f"p{i}.raw.o"),
        ]
        log = folder / f"p{i}.log"
        if stop is None:
            run(cmd, work, log)
        else:
            if stop.is_set():
                return
            with compiler(cmd, work, log) as proc:
                while proc.poll() is None:
                    if stop.wait(0.1):
                        return
                ensure(proc.returncode == 0, f"Part {i} failed. See {log}")
        print("Compiled part", i, flush=True)

    def build_extra():
        run([*base, "-c", "src/fp8pair.cu", "-o", str(pair)], work, folder / "fp8.log")

    print(
        f"Using {n} side parts, at most {workers} jobs, --threads {nvcc_threads} --split-compile {split_compile}",
        flush=True,
    )
    ready = False
    if overlap:
        ensure(previous is not None, "Overlap needs a previous complete split")
        keep, ready = checked_overlap(
            work, flags, folder, previous, n, compile_part, build_extra, workers, balance=balance
        )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            front = pool.submit(frontend, work, flags, folder)
            extra = pool.submit(build_extra)
            front.result()
            print(f"Front end {time.monotonic() - start:.1f} s", flush=True)
            if previous:
                keep = pins["preflight"](previous, folder / "stub.c", True)
            elif pin_file:
                seeded = pins["names"](pin_file)
                keep = seeded & pins["registered"](folder / "stub.c")
                print(
                    f"Seeded {len(keep)}/{len(seeded)} live pins from {pin_file.name}",
                    flush=True,
                )
            else:
                keep = set()
            extra.result()

    prev_assign_hashes = {}
    for attempt in range(1, 4):
        (root / ".sp-pin").write_text("".join(k + "\n" for k in sorted(keep)))
        if not ready:
            assign(folder / "stub.c", folder, n, keep, balance=balance)
        pins["audit"](root, "front")

        cur_hashes = {}
        to_compile = []
        to_scan = []
        for i in ids:
            h = hashlib.sha256(
                (folder / f"part{i}.inc").read_bytes() + b"\0" + (folder / f"part{i}.syms").read_bytes()
            ).hexdigest()
            cur_hashes[i] = h
            unchanged = (
                reuse_unchanged
                and attempt > 1
                and prev_assign_hashes.get(i) == h
                and (folder / f"p{i}.raw.o").is_file()
                and (i == 0 or (folder / f"p{i}.gl").is_file())
            )
            if not unchanged:
                to_compile.append(i)
                if i > 0:
                    to_scan.append(i)

        if attempt > 1:
            # Archive previous pass logs/CSVs ONLY for parts that will be recompiled,
            # preserving canonical p{i}.csv and p{i}.log filenames for reused parts.
            for i in to_compile:
                csv_p = folder / f"p{i}.csv"
                log_p = folder / f"p{i}.log"
                if csv_p.exists():
                    csv_p.rename(folder / f"pass{attempt - 1}.p{i}.csv")
                if log_p.exists():
                    log_p.rename(folder / f"pass{attempt - 1}.p{i}.log")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            if not ready:
                list(pool.map(compile_part, to_compile))
            ready = False
            results = list(pool.map(lambda i: scan(folder, i), to_scan))

        prev_assign_hashes = cur_hashes
        new = set().union(*results) if results else set()
        (folder / "newpin").write_text("".join(k + "\n" for k in sorted(new)))
        if not new:
            break
        ensure(attempt < 3, "Device-global ownership did not settle")
        keep.update(new)
        print("Repeating with", len(new), "more kernels assigned to the main module.", flush=True)

    objects = [folder / f"p{i}.o" for i in ids]
    shutil.copyfile(folder / "p0.raw.o", objects[0])

    def localize_part(i):
        obj = folder / f"p{i}.raw.o"
        loc = folder / f"p{i}.loc"
        syms = sp.check_output(["nm", str(obj)], text=True).splitlines()
        local = [v[2] for s in syms if len(v := s.split()) >= 3 and v[1] in set("TDBRSGC")]
        ensure(local, f"No strong symbols in part {i}")
        loc.write_text("".join(t + "\n" for t in local))
        sp.run(["objcopy", "--localize-symbols=" + str(loc), obj, objects[i]], check=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(localize_part, range(1, n + 1)))

    target_file = root / "cf-af3-sp"
    cmd = [str(nvcc), *target]
    if linker:
        cmd += [f"-Xcompiler=-fuse-ld={linker}"]
    cmd += [
        *objects,
        pair,
        root / stage["HOST"],
        "-lcublas",
        "-lcublasLt",
        "-ldl",
        "-o",
        target_file,
    ]
    run(cmd, work, folder / "link.log")
    pins["audit"](root, "final")
    print(f"Built {target_file} in {time.monotonic() - start:.1f} s. No GPU execution.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", type=Path, help="Verify assignment files and scan reports in an existing split"
    )
    parser.add_argument("--src", type=Path, help="Root of a trusted source tree")
    parser.add_argument("--slot", type=Path, help="New directory for all build artifacts")
    parser.add_argument("--previous", type=Path, help="Previously checked split on this host")
    parser.add_argument("--parts", type=int, default=10, help="Number of side units in the layout (default 10)")
    parser.add_argument("--jobs", type=int, help="Concurrent build tasks, including the front end and fp8pair (default parts + 3)")
    parser.add_argument("--nvcc-threads", type=int, default=0, help="Pass --threads to nvcc (default 0)")
    parser.add_argument("--split-compile", type=int, default=4, help="Pass --split-compile to nvcc (default 4)")
    parser.add_argument("--balance", action="store_true", help="Use deterministic sorted-declaration round-robin assignment")
    parser.add_argument(
        "--no-reuse-unchanged",
        action="store_true",
        help="Recompile all parts on Pass 2+ even if part{i}.inc/syms are unchanged",
    )
    parser.add_argument("--linker", choices=["gold", "lld", "bfd"], help="Host linker via -Xcompiler=-fuse-ld=...")
    parser.add_argument(
        "--pin-file",
        type=Path,
        help="Optional seed .sp-pin file of mangled c[0x4] kernel names to skip Pass 1 on cold builds",
    )
    parser.add_argument(
        "--overlap-front-end",
        action="store_true",
        help="Compile using a previous assignment while regenerating and comparing every assignment file",
    )
    args = parser.parse_args()
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be positive")
    if min(args.nvcc_threads, args.split_compile) < 0:
        parser.error("--nvcc-threads and --split-compile must be nonnegative")
    if args.overlap_front_end and not args.previous:
        parser.error("--overlap-front-end requires --previous")
    if args.pin_file and args.previous:
        parser.error("Use either --pin-file or --previous, not both")
    if args.replay:
        if args.src or args.slot or args.previous or args.pin_file:
            parser.error("--replay is a separate read-only check")
        replay(args.replay, balance=args.balance)
        return
    if not (args.src and args.slot and 1 <= args.parts <= 64):
        parser.error("Use --src and --slot, with 1 to 64 parts")
    root = args.slot.parent.resolve(strict=True) / args.slot.name
    prev = args.previous.resolve(strict=True) if args.previous else None
    pin_f = args.pin_file if args.pin_file else None
    split_build(
        args.src,
        root,
        prev,
        args.parts,
        args.overlap_front_end,
        jobs=args.jobs,
        nvcc_threads=args.nvcc_threads,
        split_compile=args.split_compile,
        balance=args.balance,
        reuse_unchanged=not args.no_reuse_unchanged,
        linker=args.linker,
        pin_file=pin_f,
    )


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (ValueError, OSError, sp.SubprocessError) as exc:
        sys.exit(f"Split stopped. {exc}")
