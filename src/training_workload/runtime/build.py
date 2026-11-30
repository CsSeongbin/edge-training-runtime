import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

from .package import package

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "native"
TRAILER = b"TWRUN003"


def build(output, ndk=None, core_source=None, core_library=None, *, optimized=False):
    ndk = ndk or os.getenv("ANDROID_NDK_HOME") or os.getenv("ANDROID_NDK_ROOT")
    if not ndk:
        raise ValueError("Set ANDROID_NDK_HOME or supply a built --runtime-template")
    compilers = list(Path(ndk).glob("toolchains/llvm/prebuilt/*/bin/clang++"))
    compilers += list(Path(ndk).glob("toolchains/llvm/prebuilt/*/bin/clang++.exe"))
    if len(compilers) != 1:
        raise ValueError("Expected one NDK host toolchain")
    if bool(core_source) != bool(core_library):
        raise ValueError("Supply --core-source and --core-library together")
    if optimized and core_library:
        raise ValueError("The optimized build uses the bundled ARM64 objects")
    if core_library:
        source = Path(core_source)
        kernel_args = ["-I"+str(source / "include"), "-I"+str(source / "vendor"), str(core_library)]
    else:
        source = NATIVE / "src"
        kernels = ["common.cpp", "io.cpp", "trace.cpp"]
        if not optimized:
            kernels += ["backend.cpp", "cpu_matmul.cpp"]
        kernel_args = ["-I"+str(NATIVE), "-I"+str(NATIVE / "include"),
                       "-I"+str(NATIVE / "third_party/opencl"),
                       '-DMOBILE_FT_BUILD_ID="edge-training-runtime-0.1.0"',
                       "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
                       *(str(source / name) for name in kernels)]
        if optimized:
            kernel_args += ["-DWORKLOAD_OPTIMIZED_TRANSFER",
                            str(NATIVE / "prebuilt/android-arm64/libworkload_optimized.a")]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "runtime"
        subprocess.run([str(compilers[0]), "--target=aarch64-linux-android31", "-std=c++20",
                        "-O2", "-Wl,--strip-all", "-static-libstdc++", "-I"+str(HERE.parent / "benchmark"),
                        "-I"+str(NATIVE), str(HERE / "main.cpp"), str(HERE / "train.cpp"),
                        str(HERE.parent / "benchmark/transfer.cpp"),
                        *kernel_args, "-ldl", "-llog", "-o", str(target)], check=True)
        target.replace(output)


def emit(graph, profile, work, plan, staging, fixed, directory, template=None):
    data = package(graph, profile, work, plan, staging, fixed)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "workload_runtime"
    with TemporaryDirectory(dir=directory) as tmp:
        built = Path(tmp) / "runtime"
        if template:
            shutil.copyfile(template, built)
        else:
            build(built, optimized=data["transfer_backend"] == "direct-aio-rolling-v1")
        with built.open("r+b") as stream:
            header = stream.read(64)
            if header[:6] != b"\x7fELF\x02\x01" or int.from_bytes(header[18:20], "little") != 183:
                raise ValueError("Expected an Android arm64 ELF runtime template")
            binary = stream.read()
            if b"training_workload.runtime/3 (Android arm64)" not in binary:
                raise ValueError("Wrong runtime template or package ABI")
            if data["transfer_backend"].encode() + b"\0" not in binary:
                raise ValueError("Wrong transfer implementation for this profile")
            stream.seek(-8, 2)
            if stream.read(8) == TRAILER:
                raise ValueError("Choose an unbound runtime template")
            stream.write(payload + struct.pack("<Q8s", len(payload), TRAILER))
        built.chmod(0o755)
        layout = dict(manifest_id=data["manifest_id"], bytes=data["asset_bytes"],
                      storages={s: dict(offset=off, bytes=data["stores"][s]["size"])
                                for s, off in data["assets"].items()})
        layout_path = Path(tmp) / "assets.json"
        layout_path.write_text(json.dumps(layout, indent=2), encoding="utf-8")
        built.replace(target)
        layout_path.replace(directory / "assets.json")
    return target


def main():
    cli = argparse.ArgumentParser(description='Build an Android runtime or attach a selected plan to a previously built runtime.')
    cli.add_argument("output", type=Path)
    cli.add_argument("--ndk", type=Path)
    cli.add_argument("--core-source", type=Path)
    cli.add_argument("--core-library", type=Path)
    cli.add_argument("--optimized", action="store_true", help="Link the bundled ARM64 objects")
    args = cli.parse_args()
    build(args.output, args.ndk, args.core_source, args.core_library, optimized=args.optimized)


if __name__ == "__main__":
    main()
