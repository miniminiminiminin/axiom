"""Assemble a portable AX distribution archive directory inside the standalone repository."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def find_binary(profile: str) -> Path | None:
    exe_name = "ax.exe" if os.name == "nt" else "ax"
    target = ROOT / Path(os.environ.get("CARGO_TARGET_DIR") or "target")
    p = target / profile / exe_name
    return p if p.is_file() else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble portable AX distribution folder")
    parser.add_argument("--out", type=Path, default=ROOT / "dist", help="Output folder")
    parser.add_argument("--profile", default="ship", choices=["release", "ship"], help="Cargo profile")
    parser.add_argument("--binary", type=Path, default=None, help="Explicit path to built ax binary")
    parser.add_argument("--no-build", action="store_true", help="Reuse prebuilt binary")
    args = parser.parse_args()

    exe = args.binary
    if exe is None:
        if not args.no_build:
            env = os.environ.copy()
            cargo_home = Path(os.environ.get("CARGO_HOME") or (Path.home() / ".cargo")).resolve()
            remap = [
                f"--remap-path-prefix={Path.home().resolve()}=/user",
                f"--remap-path-prefix={cargo_home}=/cargo",
                f"--remap-path-prefix={ROOT.resolve()}=/src",
            ]
            if os.name == "nt":
                remap.append("-C link-arg=/PDBALTPATH:%_PDB%")
            env["RUSTFLAGS"] = " ".join(filter(None, [env.get("RUSTFLAGS", "").strip(), *remap]))
            cmd = ["cargo", "build", "-p", "ax-cli"]
            cmd += ["--release"] if args.profile == "release" else ["--profile", args.profile]
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        exe = find_binary(args.profile)
    if exe is None or not exe.is_file():
        raise SystemExit("ax binary not found; build with `cargo build --profile ship -p ax-cli` or pass --binary")

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    exe_name = "ax.exe" if exe.suffix.lower() == ".exe" else "ax"
    shutil.copy2(exe, args.out / exe_name)
    shutil.copytree(ROOT / "stdlib", args.out / "stdlib")
    shutil.copytree(ROOT / "examples", args.out / "examples")
    shutil.copytree(ROOT / "docs", args.out / "docs")
    shutil.copy2(ROOT / "docs" / "reference.md", args.out / "reference.md")
    for extra in ("LICENSE", "SECURITY.md"):
        if (ROOT / extra).is_file():
            shutil.copy2(ROOT / extra, args.out / extra)

    size_mb = (args.out / exe_name).stat().st_size / (1024 * 1024)
    print(f"assembled portable AX distribution at {args.out} ({exe_name}: {size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
