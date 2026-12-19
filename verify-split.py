#!/usr/bin/env python3
"""Exercise the split and pinning logic with tiny CUDA sources. Built executables are never launched."""

from pathlib import Path
import tempfile
import sys
import subprocess as sp

here = Path(__file__).resolve().parent
script = here / "warp-split.py"


def call(*args, expected=True):
    proc = sp.run([sys.executable, "-B", str(script), *args], capture_output=True, text=True)
    if bool(proc.returncode) == expected:
        print(proc.stdout, proc.stderr)
        raise RuntimeError(f"Unexpected result from {args}")
    return proc.stdout


def test():
    with tempfile.TemporaryDirectory(prefix="warp-smoke-") as tmp:
        tmp = Path(tmp)
        src = tmp / "input"
        p = src / "af3/src"
        for name in ("af3/src", "cpp/featurise", "ef2/src", "af2/src", "plm"):
            d = src / name
            d.mkdir(parents=True)
            (d / "empty.h").write_text("#pragma once\n")
        host = src / "cpp/featurise/standalone.cpp"
        host.write_text("int host_value(int a){return a+1;}\n")
        (p / "fp8pair.cu").write_text("int unused_peer(int i){return i*5;}\n")
        code = """#include <cuda_runtime.h>
__device__ int counter;
struct Param { int* p; };
template<int C>
__global__ void demo(const __grid_constant__ Param a) {
    if constexpr(C==3) atomicAdd(&counter,1);
    a.p[threadIdx.x]=C;
}
void launch(Param a) {
"""
        code += "".join(f"  demo<{k}><<<1,32>>>(a);\n" for k in range(12))
        code += "}\nint main(){return 0;}\n"
        (p / "af3.cu").write_text(code)
        base = tmp / "first"
        opts = ["--src", src, "--parts", "2"]
        print(call(*opts, "--slot", base))
        print(call("--replay", base))
        pins = (base / ".sp-pin").read_text().splitlines()
        if not any("demoILi3E" in k for k in pins):
            raise RuntimeError("The kernel writing the device global was not pinned on this toolkit")
        call(*opts, "--slot", base, expected=False)
        new = tmp / "next"
        (p / "af3.cu").write_text(code.replace("a.p[threadIdx.x]=C;", "a.p[threadIdx.x]=C+1;"))
        print(call(*opts, "--slot", new, "--previous", base))
        print(call("--replay", new))
        if (new / ".sp/pass1.p0.csv").exists():
            raise RuntimeError("Unexpected second compilation")
        host.write_text("int different(int i){return i;}\n")
        call(*opts, "--slot", tmp / "changed", "--previous", base, expected=False)
        other = new / ".sp/part1.inc"
        other.write_text(other.read_text() + "//changed\n")
        call("--replay", new, expected=False)
        print("Split, seed, host-input check, assignment replay and failure cases passed.")


if __name__ == "__main__":
    test()
