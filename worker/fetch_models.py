# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""What `packs build m00dtool-opencv` runs: downloads the models that are not there yet,
each from a pinned address, and keeps a file only if its SHA-256 is the expected one. It
also installs the worker's packages: m00d gives a starting worker 10 seconds, which a
first download of NumPy and OpenCV can exceed."""

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

from models import FOLDER, MODELS, digest


def fetch(file, size, sha256, url):
    target = FOLDER / file
    if target.is_file() and target.stat().st_size == size and digest(target) == sha256:
        print(f"have {file}", flush=True)
        return
    print(f"downloading {file} ({size / 1e6:.1f} MB) from {url}", flush=True)
    part = target.with_name(file + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "m00dtool-opencv"})
    try:
        with urllib.request.urlopen(request, timeout=60) as reply, open(part, "wb") as out:
            done, told = 0, 0
            while block := reply.read(1 << 20):
                done += len(block)
                if done > size:
                    raise ValueError("it is larger than expected")
                out.write(block)
                if done * 10 // size > told:
                    told = done * 10 // size
                    print(f"  {min(told * 10, 100)} %", flush=True)
        if digest(part) != sha256:
            raise ValueError("what arrived is not the expected file (SHA-256 differs)")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def install():
    """The worker's Python packages, in the environment `uv run` will use."""
    print("installing the worker's Python packages", flush=True)
    script = str(Path(__file__).with_name("main.py"))
    uv = os.environ.get("UV", "uv")  # `uv run` says where it is
    subprocess.run([uv, "sync", "--quiet", "--locked", "--script", script], check=True)


def main():
    FOLDER.mkdir(exist_ok=True)
    failed = 0
    try:
        install()
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"could not install the packages: {error}", file=sys.stderr, flush=True)
        failed += 1
    for file, size, sha256, url in MODELS.values():
        try:
            fetch(file, size, sha256, url)
        except (OSError, ValueError) as error:
            print(f"could not get {file}: {error}", file=sys.stderr, flush=True)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
