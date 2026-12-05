"""Build the pinned, local search teacher (MSVC on Windows, Clang/GCC on macOS/Linux)."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kev2048_release.data import digest, write

REVISION = "41e298f4571a9505e421e3a19af7a1cb372a368c"


def _build_windows(source: Path, out: Path, wrapper: Path) -> tuple[str, str, str]:
    vswhere = (
        Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)"))
        / "Microsoft Visual Studio/Installer/vswhere.exe"
    )
    installation = subprocess.check_output(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        text=True,
    ).strip()
    vcvars = Path(installation) / "VC/Auxiliary/Build/vcvars64.bat"
    if not vcvars.is_file():
        raise RuntimeError("MSVC x64 build tools not found")

    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "LICENSE", out / "LICENSE.nneonneo-2048-ai")
    shutil.copyfile(wrapper, out / wrapper.name)
    for path in (source, out, vcvars):
        if any(char in str(path) for char in '\n\r"%&!'):
            raise ValueError("Unsupported shell metacharacter in build path")
    flags = "/nologo /O2 /W3 /Gd /MD /EHsc /std:c++17 /fp:precise /D_WINDLL /LD"
    script = out / "build.cmd"
    script.write_text(
        f'@echo off\ncall "{vcvars}"\nif errorlevel 1 exit /b %errorlevel%\n'
        f'cl {flags} /I"{source}" teacher_wrapper.cpp /Foteacher.obj /link /OUT:teacher.dll\n',
        encoding="utf-8",
    )
    result = subprocess.run(["cmd.exe", "/d", "/c", str(script)], cwd=out, capture_output=True)
    (out / "build.log").write_bytes(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("Teacher build failed; see " + str(out / "build.log"))
    return "teacher.dll", flags, "msvc"


def _posix_compiler(platform_name: str) -> str:
    candidates = ("clang++",) if platform_name == "darwin" else ("c++", "g++", "clang++")
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found
    if platform_name == "darwin":
        raise RuntimeError(
            "Apple Clang (clang++) not found; install Xcode Command Line Tools via: xcode-select --install"
        )
    raise RuntimeError(f"C++17 compiler not found on PATH (tried {', '.join(candidates)})")


def _build_posix(source: Path, out: Path, wrapper: Path, platform_name: str) -> tuple[str, str, str]:
    compiler = _posix_compiler(platform_name)
    is_macos = platform_name == "darwin"
    lib_name = "libteacher.dylib" if is_macos else "libteacher.so"
    link_flag = "-dynamiclib" if is_macos else "-shared"
    flag_list = ["-O2", "-Wall", "-std=c++17", "-ffp-contract=off", "-fPIC", link_flag]
    flags = " ".join(flag_list)

    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "LICENSE", out / "LICENSE.nneonneo-2048-ai")
    shutil.copyfile(wrapper, out / wrapper.name)
    cmd = [compiler, *flag_list, f"-I{source}", wrapper.name, "-o", lib_name]
    result = subprocess.run(cmd, cwd=out, capture_output=True)
    (out / "build.log").write_bytes(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("Teacher build failed; see " + str(out / "build.log"))
    return lib_name, flags, Path(compiler).name


def build(source, out):
    source, out = Path(source).resolve(), Path(out).resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION or subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"]):
        raise ValueError("Teacher source must be a clean checkout of " + REVISION)
    wrapper = Path(__file__).with_name("teacher_wrapper.cpp").resolve()

    if sys.platform == "win32":
        lib_name, flags, compiler = _build_windows(source, out, wrapper)
    elif sys.platform == "darwin" or sys.platform.startswith("linux"):
        lib_name, flags, compiler = _build_posix(source, out, wrapper, sys.platform)
    else:
        raise RuntimeError(f"Unsupported platform for teacher build: {sys.platform}")

    lib_sha = digest(out / lib_name)
    manifest = dict(
        schema_version=1,
        repository="https://github.com/nneonneo/2048-ai",
        revision=revision,
        platform=sys.platform,
        arch=platform.machine(),
        compiler=compiler,
        flags=flags,
        sources={
            p.name: digest(p)
            for p in [source / n for n in ("2048.cpp", "2048.h", "config.h", "platdefs.h", "LICENSE")]
        },
        wrapper_sha256=digest(wrapper),
        library=lib_name,
        library_sha256=lib_sha,
        build_log_sha256=digest(out / "build.log"),
        chance_cutoff=1e-4,
        depth_semantics="root slide, then depth chance/player layers; leaves are afterstates",
        transposition_table="upstream std::map; fresh table per root action",
        max_collection_tile=2048,
    )
    if lib_name == "teacher.dll":
        manifest["dll_sha256"] = lib_sha
    write(out / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path(".cache/teacher-2048-ai"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.source, a.out), indent=2))
