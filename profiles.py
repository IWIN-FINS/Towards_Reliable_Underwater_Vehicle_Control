"""Verify and reconstruct the field experiment sources without starting ROS."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
INDEX = json.loads((ROOT / "profiles/index.json").read_text())


def sources(name):
    for rel, expected in INDEX[name].items():
        overlay = ROOT / "profiles" / name / rel
        src = overlay if overlay.is_file() else ROOT / "hardware" / rel
        if hashlib.sha256(src.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source mismatch: {name}/{rel}")
        yield src, rel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", choices=sorted(INDEX))
    parser.add_argument("--workspace", type=Path)
    args = parser.parse_args()
    if args.profile is None:
        for name in sorted(INDEX):
            print(name, len(list(sources(name))), "files verified")
        return
    if args.workspace is None:
        parser.error("Specify --workspace for a new experiment directory")
    entries = list(sources(args.profile))
    dst = args.workspace.resolve() / args.profile
    dst.mkdir(parents=True, exist_ok=False)
    for src, rel in entries:
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        if target.suffix == ".sh":
            target.chmod(0o755)
    print(dst)


if __name__ == "__main__":
    main()
