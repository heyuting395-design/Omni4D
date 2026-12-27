"""Materialize pinned upstream runtime files, individually, from Git objects.

Run `python thirdparty/install.py`. For an offline installation, pass existing
Git repositories with --4dcodebench-source and --dreamrsi-source. Working-tree
changes, tests, cached runs, credentials and Git histories are never imported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import tomllib

HERE = Path(__file__).resolve().parent


def git(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args])


def install(name, spec, source):
    destination = HERE / name
    if destination.exists():
        record = json.loads((destination / "UPSTREAM.json").read_text())
        if record["revision"] != spec["revision"]:
            raise ValueError(f"Installed upstream revision differs: {destination}")
        for relative, expected in record["files"].items():
            if hashlib.sha256((destination / relative).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Modified upstream file: {relative}")
        print(f"{name}: verified {len(record['files'])} installed files at {record['revision']}")
        return
    with tempfile.TemporaryDirectory(prefix="omni4d-upstream-") as temporary:
        if source is None:
            source = Path(temporary) / "checkout"
            subprocess.run(["git", "clone", "--no-checkout", spec["url"], str(source)], check=True)
        revision = spec["revision"]
        resolved = git(source, "rev-parse", revision + "^{commit}").decode().strip()
        if resolved != revision:
            raise ValueError(f"Unexpected upstream revision: {resolved}")
        entries = git(source, "ls-tree", "-r", "-z", revision).split(b"\0")
        selected = []
        for entry in entries:
            if not entry:
                continue
            metadata, raw_name = entry.split(b"\t", 1)
            mode, kind, object_id = metadata.decode().split()
            relative = raw_name.decode()
            path = PurePosixPath(relative)
            if any(part in {"tests", "__pycache__", "results"} for part in path.parts):
                continue
            if not any(relative.startswith(p) if p.endswith("/") else relative == p for p in spec["paths"]):
                continue
            if kind != "blob" or mode not in {"100644", "100755"} or ".." in path.parts or path.is_absolute():
                raise ValueError(f"Unsupported upstream entry: {relative}")
            selected.append((relative, mode, object_id))
        if not selected:
            raise ValueError(f"No runtime files found in {name}")
        hashes = {}
        destination.mkdir(exist_ok=True)
        for relative, mode, object_id in selected:
            content = git(source, "cat-file", "blob", object_id)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != content:
                raise ValueError(f"Refusing to overwrite {target}")
            target.write_bytes(content)
            target.chmod(0o755 if mode == "100755" else 0o644)
            hashes[relative] = hashlib.sha256(content).hexdigest()
        record = {"url": spec["url"], "revision": revision, "files": hashes}
        (destination / "UPSTREAM.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"{name}: {len(hashes)} runtime files at {revision}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--4dcodebench-source", dest="four_source", type=Path)
    parser.add_argument("--dreamrsi-source", type=Path)
    args = parser.parse_args()
    sources = tomllib.loads((HERE / "sources.toml").read_text())
    for name, source in (("4dcodebench", args.four_source), ("dreamrsi", args.dreamrsi_source)):
        install(name, sources[name], source)


if __name__ == "__main__":
    main()
