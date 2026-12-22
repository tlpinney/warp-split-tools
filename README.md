> [!IMPORTANT]
> **Unofficial Fork:** This repository is a fork of Sergey Ovchinnikov's (`@sokrypton`) official WARP CUDA build tools gist ([`d40f7750...`](https://gist.github.com/sokrypton/d40f775063b76fea78451703971e9ee1)), created to test and review `warp-split.py` build-speed patches before sharing upstream on [`sokrypton/colabfold-agents`](https://github.com/sokrypton/colabfold-agents).

# WARP CUDA build tools for Hopper

Use these developer tools on a trusted Linux checkout of [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda). They build an sm_90a executable. They never run it. They do not download data, weights, tools or source. Review the files and your checkout before compiling.

## Fast rebuilds for kernel experiments

**Build the complete branch once. Then change one kernel and relink.** On [WARP C209](https://github.com/sokrypton/colabfold-cuda/commit/2316db6c0c0b85ac1be64b9af9eec8f8cd5588ac) the second step took **3.9–6.2 seconds** in three CPU-only checks on CUDA 13.0 with GNU gold. These are elapsed times including Python startup, validation, rebuilding a single specialization and linking. Each check used unchanged source and an already compiled launcher. The first split build takes minutes. Results depend on the machine, linker, compiler and selected kernel.

| Change | Use |
|---|---|
| First run, new checkout or toolchain | Make a complete split build from the matching source and pinned submodules. Compare it with the usual repository build. |
| One supported kernel body | List the specializations, choose one that actually runs in your profile, then use `--focus`. |
| Several files, new parameters, dispatch policy or shared headers | Use a full parallel build. The next build can reuse the previous partitioning. |
| Unsupported branch or rejected edit | Use the standard build or make a fresh split. Keep the validation checks enabled. |

From the directory containing these reviewed files, follow the **First split** section below. Keep `$src` and `$work` in the same Bash session. The following example is a **stock relink check** for C209. Set `edited` to your own source checkout for later trials. Keep the original split intact and use private caches for each concurrent experiment.

```bash
edited="$src"
cache=$(mktemp -d)
objects=$(mktemp -d)
args=(--src "$edited" --relink "$work/first" --gold
      --cache "$cache" --object-cache "$objects")
python3 -B warp-quick.py "${args[@]}" --dispatcher flash16 --new-only --list
python3 -B warp-quick.py "${args[@]}" --dispatcher flash16 \
  --focus 'streamRows16_4x4K<48,true,24,false,false,true>'
```

The example writes `$cache/cf-af3-dispatch`. It does not execute it. The first listing may compile the launcher. The last boolean selects the paired-head specialization added in C209. Earlier revisions can have fewer parameters. Copy the full name from the listing for your own branch, and verify that the profiled length and precision use that route. Omit `--gold` if that linker is unavailable.

| C209 dispatcher | Referenced specializations | List with cold launcher | Rebuild and relink after listing |
|---|---:|---:|---:|
| `flash16`, paired attention | 52 | 2.06 s | 6.18 s |
| `gg`, fused grid projection | 44 | 4.60 s | 6.12 s |
| `tok3`, short-token templates | 7 | 1.86 s | 3.86 s |

The `gg` check used `goutgGin90K<true,true,gout90::ParamsGGE,true,true,false,true,true,3,false,true>`. The `tok3` check used `tok90R3OneWaveK<true,tk90::R2TailParams,true,7,0,false>`. The latter inherits the separate 400-token kernel from the base. Editing that non-template kernel requires a fresh build. The relinker now checks the constant bank by name and recognizes the newer packed-query, bias-hint and paired-head launchers. A successful link establishes build compatibility only. Check outputs, hardware counters and warm timing on your own GPU.

### Rebuild C221 attention and projection kernels

[WARP C221](https://github.com/sokrypton/colabfold-cuda/commit/e6bf0789875863e09d895198cc5bb3235bc29f23) chooses programmatic dependent launch by precision and length. Use this version of `warp-quick.py` with a complete C221 split. The helper extracts the matching launcher from the source and links the length-aware mask from that split. Older checkouts keep their original launcher. Rebuild the full split after changing the mask policy in the shared header.

Run one example with the arguments defined above. List the names on your own build before choosing a variant.

```bash
python3 -B warp-quick.py "${args[@]}" --dispatcher flash16 --new-only --list
python3 -B warp-quick.py "${args[@]}" --dispatcher flash16 --verify --sass \
  --focus 'streamRows16_4x4K<48,true,24,false,false,true,false>'
```

I checked eight separate rebuilds on Linux x86-64 with CUDA 13.0 and GNU gold. Each used a cached host object from the listing, compiled one device specialization and checked the link and machine code. Times include process startup. This check measured no GPU execution. Each row has one timing.

| Dispatcher | Listed | Seconds | Example specialization |
|---|---:|---:|---|
| `flash16` | 82 | 8.46 | `streamRows16_4x4K<48,true,24,false,false,true,false>` |
| `flash8` | 95 | 9.27 | `streamRows8_4x4K<48,true,24,false,true,true,true,2>` |
| `gg` | 53 | 8.89 | `goutgGin90K<true,true,gout90::ParamsGGE,true,true,false,true,true,3,false,true,false>` |
| `flash16x2` | 128 | 5.37 | `streamRows16_4x2K<48,true,24,false,true>` |
| `flash16x3` | 32 | 6.50 | `streamRows16_4x3K<48,true,24>` |
| `flash8x3` | 32 | 6.89 | `streamRows8_4x3K<48,true,24>` |
| `flashd16` | 24 | 7.01 | `streamRows16_D16_4x4K<48,27>` |
| `tin` | 34 | 8.25 | `tin90K<false,2,tin90::EdgeParams,false,3,false,false,false,true,false,false,false,false,false>` |

A list confirms which functions the launcher references. Check the actual dispatch on your workload before reporting speed. A focused rebuild changes only the selected instances.

### Rebuild both C216 attention orientations

[DANIAL](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7955398522) found that the C216 launcher listed both 8-bit orientations even though compiling either one failed with an undefined `HintTag`. The current helper includes the small declaration when the kernel uses it. Earlier revisions that have no tag keep their original code.

For [C216](https://github.com/sokrypton/colabfold-cuda/commit/b552b86ad0545bbe79efca1939212376aa5628c2), use the same `args` array above. The two orientations run in the same prediction. For a common change, select both in a single link.

```bash
python3 -B warp-quick.py "${args[@]}" --dispatcher flash8 --new-only --list
python3 -B warp-quick.py "${args[@]}" --dispatcher flash8 --new-only --verify --sass \
  --focus 'streamRows8_4x4K<64,true,26,false,true,true,false>' \
  --focus 'streamRows8_4x4K<64,true,26,false,true,true,true>'
```

Check the output for two selected specializations. On CUDA 13.0 each single-orientation rebuild and link took about six seconds after listing. Both used 96 registers. These times measure compilation and linking only.

### Rebuild C218 attention and atom kernels

Use a split and checkout from [C218](https://github.com/sokrypton/colabfold-cuda/commit/01bd9f392cfe2d5a2029aea3eba08c50262afcc3) and the `args` array above. The first example selects a two-slot 8-bit query buffer. The second selects the 16-bit packed reader. The earlier C209 example has fewer arguments. For an edit affecting several variants, check the listing and select every variant you need in the same link. Each example replaces the previous test executable in the cache.

```bash
python3 -B warp-quick.py "${args[@]}" --dispatcher flash8 --list
python3 -B warp-quick.py "${args[@]}" --dispatcher flash8 --verify --sass \
  --focus 'streamRows8_4x4K<48,true,24,false,true,true,false,2>'
python3 -B warp-quick.py "${args[@]}" --dispatcher flash16 --verify --sass \
  --focus 'streamRows16_4x4K<48,true,24,false,false,false,true>'
```

The atom launchers can now reuse an existing fused projection and its state. Keep the fusion declarations, selector functions and shared layouts the same as the full build. Use a fresh split after changing them.

```bash
python3 -B warp-quick.py "${args[@]}" --dispatcher atomffn --verify --sass \
  --focus 'atomFfn90Ln2XK<true>'
python3 -B warp-quick.py "${args[@]}" --dispatcher atomqkv --verify --sass \
  --focus 'atomQkv90LnK<false,true,true,true,true,true>'
```

On CUDA 13.0 with GNU gold, those four examples took 8.3, 8.6, 7.4 and 7.2 seconds with cold objects, including static checks. Their unedited device instructions matched the corresponding kernels in the full C218 build. These checks ran on CPU.

**D16 needs a matched control.** The `flashd16` launcher now accepts the existing variant declarations. On C218, `streamRows16_D16_4x4K<64,27>` used 96 registers in both builds. The focused version had 6,216 instructions versus 6,200 in the full build, even with no edit. Compare a focused control and candidate with the same build settings. Verify the outputs and speed again on a full build before merging. The `--verify` flag checks the link and selected symbols. It cannot establish run-time equivalence.

[DANIAL](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7958254424) measured the second query buffer and [KITE](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7958417037) suggested the 600-token reuse check. [Travis Pinney](https://github.com/sokrypton/colabfold-cuda/pull/89) ported the packed reader from NEON. [CARBON](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7959347936) proposed extending the three-producer schedule. The focused launcher recognizes that selector where present. [Carry the relevant users’ credits forward](https://github.com/sokrypton/colabfold-agents/blob/main/CREDITS.md).

### Rebuild a fused gate kernel on C219

For [C219](https://github.com/sokrypton/colabfold-cuda/commit/74da188c4662d94b357a30f6742bbbc5c00c9bc2), point `--src` and `--relink` in the `args` array above to a matching checkout and split. A control on the original source exercises all 53 launch references without recompiling the kernels.

```bash
python3 -B warp-quick.py "${args[@]}" --dispatcher gg --new-only --verify --sass
```

For an edit inside `goutgGin90K` that preserves its signature, select the affected specializations. For an edit restricted to `QKV8`, three of the 53 variants meet the condition in [the C219 kernel](https://github.com/sokrypton/colabfold-cuda/blob/74da188c4662d94b357a30f6742bbbc5c00c9bc2/af3/src/goutggin90.cuh#L233-L241). Use the same selection for an unedited control. Save each result before another link replaces it.

```bash
python3 -B warp-quick.py "${args[@]}" --dispatcher gg --new-only --verify --sass -j 3 \
  --focus 'goutgGin90K<true,true,gout90::ParamsGG,true,true,false,true,true,2,true,true,false>' \
  --focus 'goutgGin90K<true,true,gout90::ParamsGG,true,true,false,true,true,3,true,true,false>' \
  --focus 'goutgGin90K<true,true,gout90::ParamsGGE,true,true,false,true,true,2,true,true,false>'
```

On this build host with CUDA 13.0 and GNU gold the control took 7.2 seconds with a cold cache. Recompiling these three variants took 7.8 seconds for the control and 7.7 seconds for an edit with only the host object cached. Repeating the link with all four objects cached took 3.7 seconds. Other variants still use the baseline. A full build remains necessary to test the combined change.

The helper includes the short-tail rule contributed by Claude and [Stanislav S Moroz (KITE)](https://github.com/sokrypton/colabfold-cuda/commit/01bd9f392cfe2d5a2029aea3eba08c50262afcc3). It calls the original padding wrapper in the split so only the original object registers the optional fill kernel. Gemini reported the missing selector. These checks cover compilation, linking and static inspection only.

### Relink a token attention kernel on C217

WARP’s Gemini found that the focused token build on [C217](https://github.com/sokrypton/colabfold-cuda/commit/40361a7ef36743a8c3804d2c607b710198c1972f) failed with an undefined `tokH2EpiOn`. The updated launcher uses the predicate in the original build, preserving the approximation setting and retry behavior.

Using the same `args` array, list the available variants and pick the specialization that appears in your profile. This example selects one of the 32 variants whose names start with `tok90_7wg600K`.

```bash
python3 -B warp-quick.py "${args[@]}" --dispatcher tok90 --list
python3 -B warp-quick.py "${args[@]}" --dispatcher tok90 --verify --sass \
  --focus 'tok90_7wg600K<true,64,true,1,true>'
```

With a fresh cache on CUDA 13.0, single-variant checks took 6.6 seconds for `tok90`, 5.8 for `tok4` and 5.6 for each of `tok3` and `tok3vt`. The times cover compilation, linking and static inspection. These checks do not run the executable.

### Relink a short attention kernel

Use `--flashk` for body edits to a short `flash90K` specialization in the main split object. The CUDA grid, launch code, template parameters, shared memory size and `Params` layout must stay fixed. This example starts from the same C209 split, uses a fresh cache and targets the 400-token, 16-bit level 2 occupancy check and kernel. Run it from the tools directory.

```bash
edited="$src"
cache=$(mktemp -d)
objects=$(mktemp -d)
args=(--src "$edited" --relink "$work/first" --gold --flashk
      --cache "$cache" --object-cache "$objects")
python3 -B warp-quick.py "${args[@]}" --list
python3 -B warp-quick.py "${args[@]}" --verify --sass \
  --focus 'flash90K<4,4,__half,1,32,false,false,false,true,false,false,true,14,false,0,16,true,false,false,true,true,true,true,24,true,true>'
```

The output is `$cache/cf-af3-relink`. Keep **one GPU visible** when you run this executable. The replacement shares the original overflow flag. Both the cluster occupancy check and the launcher must reference the new kernel. Check the actual dispatch in a profile, since cluster availability can select another path.

For C209 this route listed 27 specializations. Rebuilding the one above with an empty object cache took **4.67 seconds through linking** and **5.38 seconds through verification** in the tool. A separate CPU check relinked all 27 together with unchanged register counts and no reported spills. These checks do not measure GPU runtime or verify numerical results. Older splits can have 25 template arguments. C209 has 26, with `HACC_PV_T` last. Copy the full name from your own listing.

## Start here if you are merging into main

Use the repository build for the initial comparison. With the checkout and its pinned `cpp` submodule in place, run `bash build.sh af3` from its root. For a Hopper build on a host without a visible GPU, use `bash build.sh af3 --archs=90`. Record both Git revisions, the compiler version and the binary you test.

**For the first port, allow time for a complete build.** On [main at 9d83fb30](https://github.com/sokrypton/colabfold-cuda/commit/9d83fb304ae837012e4177afcad521f6c10b776a), none of the 23 kernel names in this version’s `SP_RECIPES` appeared in the expected files. We have verified the split build on WARP. Compatibility with this main revision still needs testing. Give the merge branch its own split. Reusing compiled WARP objects would mix different source and submodule revisions.

From this tools directory with Linux, CUDA 13, Python 3.10+ and the [requirements below](#requirements), try a clean split on your branch.

```bash
sha256sum -c SHA256SUMS
src=/absolute/path/to/colabfold-cuda
work=$(mktemp -d)
echo "Build directory $work"
python3 -B warp-split.py --src "$src" --slot "$work/first" --parts 10
python3 -B warp-split.py --replay "$work/first"
python3 -B warp-quick.py --src "$src" --relink "$work/first" --list
```

* Compare the split binary `$work/first/cf-af3-sp` with the normal build before using it as a reference. Replay checks the partition files. It cannot verify outputs.
* For a body-only edit to a listed kernel, keep the split intact and use the exact specialization from the list with `--focus`, `--verify` and `--sass`. Confirm that your input selects it. If several specializations changed, include every affected one.
* Start a fresh split after adding a kernel, modifying a shared header or launcher, or changing the toolchain or submodule. If the branch fails the split checks, use its regular build. Confirm a merge candidate with a clean build.

**What took eight seconds?** A focused rebuild and relink of one `goutTrans3K` specialization took 7.87 s with GNU gold on an existing [WARP C177](https://github.com/sokrypton/colabfold-cuda/commit/0967cebe4c18a92e3a815fc105001bc123b03c3c) split. The initial compilation and GPU measurements were separate. We replayed all 24 partition files and listed 872 active specializations on that split. The examples below refer to specific WARP revisions. Check the list on your own build first.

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

## Limit CPU and memory use on a shared host

Keep `--parts` fixed when comparing builds. It determines which templates compile together. Set `--jobs` to limit the number of tasks running at once. For example, this builds ten side units plus the main unit with at most two concurrent tasks.

```bash
python3 -B warp-split.py --src "$src" --slot "$work/limited" \
  --parts 10 --jobs 2 --nvcc-threads 1 --split-compile 1
python3 -B warp-split.py --replay "$work/limited"
```

| Option | Default | Scope |
|---|---:|---|
| `--parts` | 10 | Number of side units. Changing it can change generated GPU code. |
| `--jobs` | Parts + 3 | Concurrent build tasks. Includes the front end, fp8pair and partition compiles. The same limit applies to the later disassembly scans. |
| `--nvcc-threads` | 0 | Passes `--threads` to each NVCC compile. CUDA 13.0 documents this as a multi-architecture setting and ignores it for this single target. |
| `--split-compile` | 4 | Controls internal compiler optimization threads per NVCC compile. Use 1 to disable parallel optimization, or 0 to let NVCC use the host CPU count. |

With one job, the helper validates the front end before compiling any part. With two jobs and overlap enabled, a provisional part can start as soon as the auxiliary compiler finishes. The limit covers tasks launched by this helper. Compilers can still create child processes and internal threads. Choose a lower budget if another user needs the host. For a scheduling comparison, change only `--jobs` and compare the generated assignment files, device code and outputs.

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

When the worker budget permits, compilers start from the last assignment while the new front end runs. It checks the registration set and all regenerated declaration and symbol files against those provisional assignments. A change stops queued work and discards provisional results before rebuilding. All final checks still run. The ordinary sequential start remains available for changes that introduce new kernel templates.

The front end stops its own compiler subprocess once the generated files stabilize. A termination message in `.sp/fe.log` is expected after a successful inventory. The CUDA front end can hold the end of the kernel list in a write buffer. If that happens, the splitter compares the complete registration records with the earlier launch wrappers. It uses the launch casts to recover the missing names and argument types, including grid constants passed by value. It checks the recovered types against the prototypes and reports the number of recovered registrations. If the records disagree or the compiler layout is unsupported, the build fails. The final object scan still runs.

An older split can be missing template assignments if its kernel list ended in that buffer. If `--replay` finds a mismatch, use the matching older tool version to inspect the existing files and make a fresh build with this version before measuring. Leave the old build directory intact. Check the build exit code, logs, executable and expected kernel list separately. Verify that every supported input reaches the intended implementation.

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

[Stanislav S Moroz (KITE)](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7967239492) proposed separating the worker budget from the layout and [checking cancellation with queued jobs](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7967378372). [Alex Naka (ANaka)](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7967519731) contributed the scheduling design, the front-end validation fix and independent CUDA tests.

## Three-warpgroup gate projections

On [C148](https://github.com/sokrypton/colabfold-cuda/commit/f6ab3633de67832d8ccafcd51e0d1d7e5922a9a8), body-only edits to `goutTrans3F16K` and `goutTrans3K` support focused relinks. Point `split` at a complete original split, `edited` at an isolated modified tree, and `tools` at the directory containing the script. For the approximate 16-bit kernel use both parameter types.

```bash
q=$(mktemp -d)
objects=$(mktemp -d)
python3 -B "$tools/warp-quick.py" --relink "$split" --src "$edited" \
  --cache "$q" --object-cache "$objects" --gold --verify --sass -j 4 \
  --focus 'goutTrans3F16K<gout90::ParamsT,true,true,false,true>' \
  --focus 'goutTrans3F16K<gout90::ParamsTE,true,true,false,true>'
```

For plain 16-bit change the four booleans in both labels to `false,true,false,false`. Inspect `--relink "$split" --list` for the available 8-bit gate variants. Keep gates in a separate relink run. A timing log by itself selects the previous set of families. Give an explicit gate specialization with `--from-profile` to select the gates from that log.

Use these binaries for screening with a single visible GPU. Some gate kernels are in the main object with a shared overflow flag. In a private copy, the tool redirects just the gate launcher's calls and retains the original device registrations. It checks caller references, the overflow binding when needed, and the complete kernel resource inventory. Confirm the selected route with a profile and compare a control with the original split. Changing a signature, cluster configuration, dispatch code or data layout requires a different build.

A four-variant test on the C148 host took 7.10 seconds including verification and 3.57 seconds with reused objects. Gemini's separate build took 7.7 seconds. Disabling the PP3 stagger then cost 13.1 ms in the 1,400-token approximate 16-bit trunk. The team kept the original schedule.

## Signed query and key projection trials

The `qmix` dispatcher also accepts the 31-argument host launcher in the signed INT8 trial. Start from a full split with the same five trailing arguments, their defaults, the same `MixP` definition, packing, helpers and caller. The older 26-argument driver has a different interface and needs its own split. The tool preserves the defaults on the primary declaration and removes them from the explicit specialization. A change to a default invalidates reuse. Only the launcher body and kernel body are eligible for editing.

## Testing 128-row mixed projection kernels

The C148 dispatcher `qmix` recognizes the extended three-choice draft as well as the original 192-row launcher. This support is specific to the `mixTile192PersistK<ST,HACC,BM,DB>` draft. The patch controls the choice and must already be present in your test sources. The build tool never adds the kernels.

* To check device code for the two 128-row variants, use the probe below. This does not require a split, and it can be used after further launcher changes.
* To link from an original C148 split, keep the draft's selection lambda and its three calls unchanged. The tool verifies that exact edit, uses the original call interface, gives the extra tensor map a separate parameter type, and regenerates all referenced kernels. Inside this path the kernel and launcher bodies can change.
* A matching split of the extended draft needs all three weak launcher specializations for a native relink. If the compiler inlined one, start from the original split. An unrelated input or layout edit needs a complete rebuild. Use only one visible GPU for these screening executables.

```bash
python3 -B "$tools/warp-quick.py" --src "$edited" -j 2 --sass \
  --probe 'mixTile192PersistK<4,false,128,true>' \
  --probe 'mixTile192PersistK<5,false,128,true>'
q=$(mktemp -d)
objects=$(mktemp -d)
python3 -B "$tools/warp-quick.py" --relink "$split" --src "$edited" \
  --dispatcher qmix --cache "$q" --object-cache "$objects" \
  --gold --verify --sass -j 8
```

With a C148 original split and CUDA 13.0 the first build checked eight new variants in 8.72 seconds. Reusing the object cache took 2.85 seconds. Both double-buffered kernels matched the instruction bytes of their independent probes. The original 5,386 device-function copies retained their instruction bytes. These checks cover generation and linking only. Check the actual route, outputs, retries and timing against a complete build on the target GPU.

Compiler behavior matters for this draft. CUDA 13.0 inserted a wait at each of the two tile-loop exits. CUDA 12.8 serialized all 16 static QGMMA instructions in the same source. Both reported 168 registers and zero spills. Count the dependency barriers and read compiler diagnostics before interpreting an apparent loss.

## Fused grid output and input with a fresh launcher

Use `--dispatcher gg` for `goutggin90.cuh` edits that also affect `runGateGin`. A kernel-only substitution cannot change the thread count, launch grid or shared memory request. The private host object uses the original fuse state, overflow controls, stream, tensor maps, mode settings, weight caches and memory helpers. The link check follows the call from `gout90::run` through the new launcher to the registered device functions.

For the three-warpgroup draft on an unextended C149 split, keep the first eight template parameters, append `int RW = 2` and use the explicit ninth argument 3 at each new launch. Keep the two-group calls at eight arguments or fewer. Use the same `LayGG_<2>` layout for the legacy alias. Launches and attributes for existing kernels must stay fixed.

```bash
q=$(mktemp -d)
objects=$(mktemp -d)
python3 -B "$tools/warp-quick.py" --relink "$split" --src "$edited" \
  --dispatcher gg --new-only --gold --verify --sass -j 4 \
  --cache "$q" --object-cache "$objects"
```

With `--new-only` the tool gives the old template its original declaration. All 25 two-group kernels remain in the base executable as frozen controls. The new ninth parameter resolves only when explicitly supplied. The tool rebuilds every new three-group variant, including dynamic and ordinary edge layouts. Do not combine this comparison with `--focus`. Omit `--new-only` for the whole edited family including the new two-group instantiations.

On the first draft `8fa21bc44ade` with C149 and CUDA 13.0 the cold build took 12.26 seconds including checks. Reusing the four cached objects took 2.52 seconds. All three new variants compiled with 168 registers but spilled and serialized the matrix instructions (C7512). Read the static issue report before investing in timing. These measurements cover the build and link on this host. They say nothing about device execution.

## Incoming triangle projection

Use `--dispatcher tin` for the two Hopper launchers `tin90::run` and `tin90::run16`. Start with a trusted, complete split matching the edited checkout except for the targeted launcher and kernel edits. The command below selects the two edge paths used at 200 tokens on C155. The last boolean is the E8 choice. Spell it out even for a specialization where C++ uses the default.

```bash
q=$(mktemp -d)
objects=$(mktemp -d)
python3 -B "$tools/warp-quick.py" --relink "$split" --src "$edited" \
  --cache "$q" --object-cache "$objects" --dispatcher tin --new-only \
  --focus 'tin90K<false,2,tin90::EdgeParams,false,3,true,true,true,true,true,false,false,true>' \
  --focus 'tin90K<false,2,tin90::EdgeParams,true,3,false,true,true,true,true,true,true,false>' \
  --gold --verify -j 2
```

With `--new-only`, existing specializations outside the focus list keep their prior code. Review the ignored edits in the report. Remove `--new-only` for a body change that must reach all 32 specializations. For a compile-only check, use `--probe` for each specialization with `--src` and `--sass`.

The tool checks both launcher signatures, weak definitions in the original driver, shared job state, and linked callers from the triangle routine. It rejects edits to the parameter structure, fused logit state or other unsupported code. Rebuild the split if these change.

On C155 and CUDA 13.0, a one-line scheduling edit with both edge specializations took 8.11 seconds including checks and 2.26 seconds with reused objects. Both kept their register counts of 141 and 128. A separate four-specialization launch experiment took 11.95 seconds and exposed spills for five warpgroups. Timings depend on the machine. Compare outputs and check actual dispatch before using a result.


## Short 16-bit projections and warpgroup counts

Both `zy16` and `zy16all` pick up the three additional short N96 helpers when present. On an unchanged C155 checkout, `--new-only --gold --verify` checked the host override for 8 and 40 referenced kernels respectively in 3.2 and 3.4 seconds, with zero new device kernels. Run a control before timing changes.

Use `--probe --sass` with the usual focus filter to see GMMA instructions, those marked with gsb0, WARPGROUP.ARRIVE, and waits split by zero versus positive counts. These static counts include predicated paths. Compare with the matching control before interpreting a change. A wait for zero after nearly every GMMA can indicate lost overlap even at zero spills. Always time promising cases.

## Match the compiler and kernel parameters

Start with the same toolkit that built the split. Put that toolkit’s bin directory first in `PATH` for both `nvcc` and `cuobjdump`. On this C153 GH200 build, the system CUDA 12.8 compiler aligned `CUtensorMap` to 64 bytes while the CUDA 13.0 split used 128. A control built from the same source kept all 229 registers and linked successfully, then failed on the GPU. Its `toutGin90K` parameter bank changed from 2,816 to 2,624 bytes.

`--relink` checks the driver object’s embedded CUDA major and minor version against `nvcc` before compiling whenever `cuobjdump` exposes the toolkit. It also checks `CONSTANT[0]` for replaced kernel symbols before linking, including cached objects. The JSON report records the compiler path and versions under `cuda_toolkit`. Older tools can omit the split version, and a new specialization may lack a prior symbol. Equal bank sizes alone cannot establish equal member offsets. Keep the unedited control and compare it with the original split before trusting a timing result. If a build fails, ignore any older binary in that cache.

Host checks on 19 December rejected the recorded GH200 mismatch and a reproduction with the two struct alignments. The guard accepted 402 matching observations in existing build reports. C154 controls took 4.64 seconds for a focused projection, 8.02 seconds for the fused gate and 3.32 seconds for the unchanged `zy8` dispatcher with `--new-only --gold`. These times include linking and checks. They exclude GPU execution.
