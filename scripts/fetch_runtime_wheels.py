"""Recover a slow Windows/Python 3.12 install using hash-verified wheels from uv.lock.

Run uv export to .wheelhouse/requirements.txt first. This only downloads files;
uv remains responsible for dependency resolution and installation.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import sys
import tomllib
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / ".wheelhouse"


def normalized(name):
    return name.lower().replace("_", "-").replace(".", "-")


def compatible(wheel):
    filename = urllib.parse.unquote(wheel["url"].rsplit("/", 1)[-1])
    _, py, abi, platform = filename[:-4].rsplit("-", 3)
    if platform not in {"win_amd64", "any"}:
        return 0
    for tag in py.split("."):
        if tag == "cp312" and abi in {"cp312", "abi3", "none"}:
            return 3000
        if tag.startswith("cp3") and tag[2:].isdigit() and int(tag[2:]) <= 312 and abi == "abi3":
            return 2000+int(tag[2:])
        if tag == "py3" or (tag.startswith("py3") and tag[2:].isdigit() and int(tag[2:]) <= 312):
            return 1000+(int(tag[2:]) if tag[2:].isdigit() else 0)
    return 0


def fetch(wheel):
    filename = urllib.parse.unquote(wheel["url"].rsplit("/", 1)[-1])
    destination = OUTPUT / filename
    if destination.resolve().parent != OUTPUT.resolve():
        raise ValueError("Unsafe wheel path")
    expected = wheel["hash"].removeprefix("sha256:")
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected:
        return filename
    partial = destination.with_suffix(".partial")
    try:
        with urllib.request.urlopen(wheel["url"], timeout=90) as response, partial.open("wb") as target:
            while block := response.read(128 * 1024):
                target.write(block)
        if hashlib.sha256(partial.read_bytes()).hexdigest() != expected:
            raise ValueError("Wheel hash does not match uv.lock: " + filename)
        partial.replace(destination)
        return filename
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def main():
    if sys.version_info[:2] != (3, 12) or sys.platform != "win32":
        raise SystemExit("This recovery helper targets Windows with Python 3.12 only")
    if "--build" in sys.argv:
        # PEP 517 build tools are not part of the runtime lock. Their PyPI hashes
        # are verified separately; packaging and pluggy are runtime dependencies.
        for name in ["hatchling", "pathspec", "trove-classifiers", "tomlkit", "editables"]:
            with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=60) as response:
                metadata = json.load(response)
            choices = [{"url":item["url"],"hash":"sha256:"+item["digests"]["sha256"]} for item in metadata["urls"] if item["filename"].endswith(".whl")]
            choices = [item for item in choices if compatible(item)]
            if not choices:
                raise ValueError("No compatible build wheel for " + name)
            print("Verified " + fetch(max(choices,key=compatible)), flush=True)
        return
    wanted = set(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s;]+)", (OUTPUT / "requirements.txt").read_text(), re.M))
    wanted = {(normalized(n), v) for n, v in wanted}
    cached = set()
    for path in (ROOT / ".uv-cache" / "archive-v0").glob("*/*.dist-info"):
        name, version = path.name.removesuffix(".dist-info").rsplit("-", 1)
        cached.add((normalized(name), version))
    lock = tomllib.loads((ROOT / "backend" / "uv.lock").read_text())
    wheels = []
    for package in lock["package"]:
        key = (normalized(package["name"]), package["version"])
        if key not in wanted or key in cached:
            continue
        choices = [w for w in package.get("wheels", []) if compatible(w)]
        if choices:
            wheels.append(max(choices, key=compatible))
    print(f"Fetching {len(wheels)} uncached compatible runtime wheels", flush=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(fetch, wheel) for wheel in wheels]
        for future in as_completed(futures):
            print("Verified " + future.result(), flush=True)


if __name__ == "__main__":
    main()
