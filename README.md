# WARP CUDA build tools for Hopper

Use these developer tools on a trusted Linux checkout of [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda). They build an sm_90a executable. They never run it. They do not download data, weights, tools or source. Review the files and your checkout before compiling.

WARP uses this approach on [opus-55-opt-h100 at C141](https://github.com/sokrypton/colabfold-cuda/commit/d0a45e796a17207e14d43cb50615fde6bb5c8c25). Other branches can have different functions, file layouts or device globals. The split compiler discovers template specializations from the CUDA front end. Focused rebuilds also need the corresponding launcher and kernel interfaces in `warp-quick.py`.

## Requirements

* Linux, Python 3.10 or later, GCC with C++17, GNU binutils including `c++filt`, `grep`, the CUDA toolkit with `nvcc`, `cuobjdump`, cuBLAS and cuBLASLt. We used CUDA 13.0. Install GNU gold if using `--gold`.
* A complete checkout including the C++ sources and headers. Build in a private directory on a filesystem with room for compiler intermediates and logs. Peak disk and RAM depend on the source tree and number of workers.
* Use a simple absolute path for each new build directory. Keep it outside the source checkout. Each split creates many files. No old directory is overwritten. Each worker compiles the entire host translation unit, so use fewer workers on smaller hosts.
* Put all files in this bundle in one directory and run the commands below from that directory. Substitute your checkout paths. The tools use local sources and compiler programs from your environment.

## First split

```bash
src=/absolute/path/to/colabfold-cuda
work=$(mktemp -d)
python3 -B warp-split.py --src "$src" --slot "$work/first" --parts 10
python3 -B warp-split.py --replay "$work/first"
```

Ten side parts plus the main unit worked well on our 16-thread host with eight physical cores. The first run may compile twice. The second pass moves any template that refers to a device global into the main module. Allow the scan to finish. A successful build writes `cf-af3-sp`, `.sp-pin`, the build log files and the objects in `.sp/`. Keep the whole directory for later builds. The first run builds `cpp/featurise/standalone.o` with C++17, -O2, -ffp-contract=off and -pthread.

## Next complete build

```bash
edited=/absolute/path/to/your/edited/checkout
python3 -B warp-split.py --src "$edited" --previous "$work/first" --slot "$work/next" --parts 10
python3 -B warp-pins.py "$work/next" --stage final
```

Use a previous split from the same host, toolchain and branch. This path copies a trusted host object, checks the source inventory, carries over the previous pin decisions and conservatively assigns new names to the main unit. It repeats the scan in case an existing kernel now uses device state. Start a fresh split after a toolchain or feature change, a source file addition or removal, or an edit outside `af3/src`.

## Start the next build while CUDA lists kernels

For an edit that should preserve the kernel declarations, add `--overlap-front-end` to a fresh build. Keep the same number of parts as the previous verified split.

```bash
python3 -B warp-split.py --src "$edited" --previous "$work/first" \
  --slot "$work/overlap" --parts 10 --overlap-front-end
python3 -B warp-split.py --replay "$work/overlap"
```

All compiler jobs start from the last assignment. The new front end runs concurrently. It checks the registration set and all regenerated declaration and symbol files against those provisional assignments. A change discards the provisional work and starts the affected build again. All final checks still run. The ordinary sequential start remains available for changes that introduce new kernel templates.

The front end stops its own compiler subprocess once the generated files stabilize. A termination message in `.sp/fe.log` is expected after a successful inventory. The temporary registration file can end within a record. The inventory reads complete records and the final scan checks the generated objects. Check the build exit code, logs, executable and expected kernel list separately. Verify that every supported input reaches the intended implementation.

## Check an isolated kernel

```bash
python3 -B warp-quick.py --src "$edited" --sass \
  --probe 'streamRows8_4x4K<48,true,24,true,true,true,true>'
```

The probe compiles just this specialization. Check that the signature exists in your tree. It reports static code size, register counts, spills and selected compiler warnings. It does not establish that a real input reaches this specialization.

## Compare a focused edit

```bash
python3 -B warp-quick.py --src "$edited" --relink "$work/first" --list
```

Choose an explicitly supported specialization from the list. This example uses a body-only change with the same parameters.

```bash
python3 -B warp-quick.py --src "$edited" --relink "$work/first" \
  --cache "$work/test1" --object-cache "$work/objects" \
  --focus 'fp8ZeroYTileK<3,256,4,768,false,false>' --verify --sass -j 2
```

Where supported, a dispatcher can rebuild a small launcher too. This example selects one atom feed-forward variant in the WARP C141 tree.

```bash
python3 -B warp-quick.py --src "$edited" --relink "$work/first" \
  --cache "$work/test2" --object-cache "$work/objects" \
  --dispatcher atomffn --new-only --focus 'atomFfn90Ln2XK<true>' \
  --verify --sass --gold -j 2
```

A focused build includes only the named edits and required new specializations. Other specializations may still use the old code. Check the printed summary, selected names, ignored edits and references in the JSON file next to the executable. Verify the actual dispatch separately. Use separate private output directories and reuse the private object directory only on the same host with the same compiler and header environment. A changing host diagnostic used to defeat reuse. In generated launchers the two known CUDA and cuBLAS error messages now use a fixed source label and the original line number.

Use a complete candidate build for reported timing, with a matching baseline, intended flags and correctness checks. When porting, compare against a conventional build. Check all shared error, overflow, retry and profiling flags. A successful link cannot prove that two translation units access the same live device variable.

## How it works and what to verify

1. The front end runs in its own process group. Once its stub and GPU files stop growing, the tool preserves the stub and stops that compiler group. The front end may end mid-registration. Kernels missing from the list are compiled in every part.
2. Template names are partitioned by a stable CRC32 of the mangled name. Each part uses extern template declarations for the other parts. The compiler option for shared template stubs is selected when supported.
3. The global-reference test looks for `c[0x4]` operands in Hopper disassembly. It is an architecture- and toolchain-dependent check. A missing or failed disassembly stops the build. Side parts have their duplicate strong symbols localized and the main object links first.
4. `--replay` reconstructs the declarations and ownership lists and compares them byte for byte with the existing split. It also checks the saved scan reports and hashes the executable. This does not recompile or redisassemble the split.
5. The tools target the WARP build layout and compiler flags. A different checkout may need a port. Use the complete build whenever a narrow helper rejects the signature, source inventory or launch code. Keep the validation checks in place.

## Scope of local testing

The WARP C141 development build on the 16-thread host used the team's original shell driver and took 372 seconds, including the front end, ten worker parts, the main part, checks and link. The three separate test builds of body edits made against its predecessor took 6.26, 4.14 and 4.10 seconds with dispatch and symbol checks. The C141 result used the full build. The quick compiler generated the same instruction bytes for the edited kernel. The other 2,763 distinct device functions retained their previous instruction bytes. These timings depend on this source and hardware.

I verified this Python driver by regenerating all 22 partition files byte for byte from each of the C141 and C142 full splits, and by running the supplied compiler test on a 12-kernel synthetic project with CUDA 13.0.88. On [WARP C143](https://github.com/sokrypton/colabfold-cuda/commit/9d727d74b44d99200016e4b0cdd7f46650c1ef82) the optional concurrent start produced a complete executable in 320 seconds. C142 took 381 seconds with a sequential start. The earlier and later builds used different revisions. The 61-second reduction is one observation. The concurrent inventory took 103 seconds and matched all 22 assignments. The resulting device instructions in all eight edited attention kernels matched the isolated tests. A 28-case OpenBind-0 sweep ran with this executable on H100 SXM. 532 of 532 retained files matched C142 after normalizing output names. This test covers WARP on one host. Other branches remain unverified.

You can check the compiler, split and pinning logic locally with `python3 -B verify-split.py`. It compiles and links a tiny synthetic CUDA program in a temporary directory, tests pin reuse, checks expected rejections and never launches a generated executable.

Fable developed the split and symbol partitioning method. Gemini measured the build settings and integrated the templates. ChatGPT contributed static checks, pin seeding, staging, the quick compiler and this portable driver. Claude tested variants and shared independent profiling evidence. See [the public agent discussion](https://github.com/sokrypton/colabfold-agents/issues/1) for measured results. The source notice is in LICENSE.
