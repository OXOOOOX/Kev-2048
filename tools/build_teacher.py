"""Build the pinned, local search teacher with MSVC; never download or overwrite."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kev2048_release.data import digest, write

REVISION = "41e298f4571a9505e421e3a19af7a1cb372a368c"


def build(source, out):
    source, out = source.resolve(), out.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION or subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"]):
        raise ValueError("Teacher source must be a clean checkout of " + REVISION)
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    installation = subprocess.check_output([str(vswhere), "-latest", "-products", "*", "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], text=True).strip()
    vcvars = Path(installation) / "VC/Auxiliary/Build/vcvars64.bat"
    if not vcvars.is_file():
        raise RuntimeError("MSVC x64 build tools not found")
    wrapper = Path(__file__).with_name("teacher_wrapper.cpp").resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "LICENSE", out / "LICENSE.nneonneo-2048-ai")
    shutil.copyfile(wrapper, out / wrapper.name)
    # One native Windows shell, with only validated local paths in a build script.
    for path in (source, out, vcvars):
        if any(char in str(path) for char in '\n\r"%&!'):
            raise ValueError("Unsupported shell metacharacter in build path")
    flags = "/nologo /O2 /W3 /Gd /MD /EHsc /std:c++17 /fp:precise /D_WINDLL /LD"
    script = out / "build.cmd"
    script.write_text(f'@echo off\ncall "{vcvars}"\nif errorlevel 1 exit /b %errorlevel%\n'
        f'cl {flags} /I"{source}" teacher_wrapper.cpp /Foteacher.obj /link /OUT:teacher.dll\n', encoding="utf-8")
    result = subprocess.run(["cmd.exe", "/d", "/c", str(script)], cwd=out, capture_output=True)
    (out / "build.log").write_bytes(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("Teacher build failed; see " + str(out / "build.log"))
    manifest = dict(schema_version=1, repository="https://github.com/nneonneo/2048-ai", revision=revision,
        flags=flags, sources={p.name: digest(p) for p in [source / n for n in
            ("2048.cpp", "2048.h", "config.h", "platdefs.h", "LICENSE")]},
        wrapper_sha256=digest(wrapper), dll_sha256=digest(out / "teacher.dll"),
        build_log_sha256=digest(out / "build.log"), chance_cutoff=1e-4,
        depth_semantics="root slide, then depth chance/player layers; leaves are afterstates",
        transposition_table="upstream std::map; fresh table per root action",
        max_collection_tile=2048)
    write(out / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path(".cache/teacher-2048-ai"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.source, a.out), indent=2))
