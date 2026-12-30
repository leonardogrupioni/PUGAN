"""Download the images that are not in the repository and place them in the expected folders.

    python tools/download_data.py [--skip-raw]

  pugan/real_images   200 photos of Stanford Dogs and 20 photos of Amora
  pugan/fakes_raw     880 synthetic images as returned by the generators (1.2 GB)

The photos of Amora and the synthetic images come from https://doi.org/10.5281/zenodo.25728781 and
the other photos from the Stanford Dogs page. Every file is compared with pugan/checksums.sha256.
Files that are already correct are not downloaded again, so the script can be interrupted and
executed again. With --skip-raw the synthetic images are left out, since only the notebook and
tools/published.py need them. Uses only the standard library of Python."""
import argparse
import hashlib
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "pugan"
TEMP = DATA.parent / "build/downloads"
ZENODO = "https://zenodo.org/records/25728781/files/{}?download=1"
STANFORD = "https://vision.stanford.edu/aditya86/ImageNetDogs/images.tar"
ARMS = ["flux_ctx", "flux_ctxq", "gemini_ctx", "gemini_ctxq"]


def checksums(prefix=""):
    """Path relative to pugan/ and SHA-256 of each image whose path starts with prefix."""
    lines = (DATA / "checksums.sha256").read_text().splitlines()
    pairs = (line.split("  ", 1) for line in lines)
    return {path: digest for digest, path in pairs if path.startswith(prefix)}


def is_correct(path, digest):
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest


def missing(expected):
    return {p: d for p, d in expected.items() if not is_correct(DATA / p, d)}


def connect(url, attempts=5):
    request = urllib.request.Request(url, headers={"User-Agent": "pugan-download/1.0"})
    for attempt in range(1, attempts + 1):
        try:
            return urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == attempts:
                raise
            wait = e.headers.get("Retry-After") or ""
            wait = min(int(wait), 120) if wait.isdigit() else 15 * attempt
            print(f"  server busy ({e.code}), waiting {wait}s", flush=True)
            time.sleep(wait)


def store(source, path, digest):
    """Write a file under a temporary name and keep it only if its checksum is correct."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        shutil.copyfileobj(source, f)
    if not is_correct(part, digest):
        part.unlink()
        sys.exit(f"The checksum of {path.name} is different from the expected one.")
    part.replace(path)


def from_zenodo(name, expected):
    """Download one zip and extract the expected files, identified by their names."""
    todo = missing(expected)
    print(f"{name}: {len(expected) - len(todo)} of {len(expected)} files already here", flush=True)
    if not todo:
        return
    TEMP.mkdir(parents=True, exist_ok=True)
    archive = TEMP / name
    with connect(ZENODO.format(name)) as r, open(archive, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    with zipfile.ZipFile(archive) as z:
        members = {Path(m).name: m for m in z.namelist() if not m.endswith("/")}
        for path, digest in todo.items():
            with z.open(members[Path(path).name]) as f:
                store(f, DATA / path, digest)
    archive.unlink()


def from_stanford(expected):
    """Read the archive of 750 MB as a stream and stop after the last pug, without saving it."""
    todo = missing(expected)
    print(f"Stanford Dogs: {len(expected) - len(todo)} of {len(expected)} files already here", flush=True)
    if not todo:
        return
    left = {Path(p).name: p for p in todo}
    with connect(STANFORD) as r, tarfile.open(fileobj=r, mode="r|") as tar:
        for member in tar:
            path = left.pop(Path(member.name).name, None)
            if path:
                store(tar.extractfile(member), DATA / path, todo[path])
            if not left:
                return
    sys.exit(f"{len(left)} photos not found in the archive, for example {next(iter(left))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--skip-raw", action="store_true", help="do not download the raw synthetic images")
    args = parser.parse_args()

    photos = checksums("real_images/")
    stanford = {p: d for p, d in photos.items() if Path(p).name.startswith("n02110958_")}
    from_zenodo("amora_photos.zip", {p: d for p, d in photos.items() if p not in stanford})
    from_stanford(stanford)
    if not args.skip_raw:
        for arm in ARMS:
            from_zenodo(f"fakes_raw_{arm}.zip", checksums(f"fakes_raw/{arm}/"))
    print("All files are in place. The next step is python tools/prepare_stanford.py")


if __name__ == "__main__":
    main()
