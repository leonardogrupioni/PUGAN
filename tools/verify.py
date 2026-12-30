"""Compare the images and the tables of this copy with the published ones.

    python tools/verify.py [REVISION]

The images are compared by SHA-256 with pugan/checksums.sha256. The tables in pugan/results are
compared with the version stored in git, which is HEAD by default, since the scripts write over them.
The largest difference of each table is shown, relative to the published value when it is above 1.

Most tables should agree to 0.001. The ones that depend on training new heads may change with the
device and accept 0.02, which is about four times the standard deviation expected between two
executions with other seeds. The process ends with status 1 when a file differs."""
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from download_data import DATA, checksums, is_correct

RETRAINED = {"backbones_measures.csv", "backbones_exposure.csv", "image_effect_by_judge.csv",
             "exposure_no_amora.csv", "sweep_effects.csv", "sweep_levels.csv"}


def check_images():
    ok = True
    groups = {}
    for path, digest in checksums().items():
        folder = str(Path(path).parent)
        state = "missing" if not (DATA / path).exists() else "equal" if is_correct(DATA / path, digest) else "different"
        groups.setdefault(folder, {"equal": 0, "different": 0, "missing": 0})[state] += 1
    print(pd.DataFrame(groups).T.to_string())
    if any(g["missing"] for g in groups.values()):
        print("Missing images can be obtained with tools/download_data.py and tools/prepare_stanford.py.")
    if any(g["different"] for g in groups.values()):
        print("Different images in normalized_v2 usually come from another version of pillow.")
        ok = False
    return ok


def published(name, revision):
    out = subprocess.run(["git", "show", f"{revision}:pugan/results/{name}"], cwd=DATA.parent, capture_output=True)
    return pd.read_csv(io.BytesIO(out.stdout)) if out.returncode == 0 else None


def difference(new, old):
    """Largest numerical difference, or None when the rows, the columns or the texts are not the same."""
    if list(new.columns) != list(old.columns) or len(new) != len(old):
        return None
    worst = 0.0
    for c in old.columns:
        if pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(new[c]):
            a, b = new[c].to_numpy(float), old[c].to_numpy(float)
            if (np.isnan(a) != np.isnan(b)).any():
                return None
            d = np.abs(a - b) / np.maximum(1, np.abs(b))
            worst = max(worst, np.nanmax(d, initial=0.0))
        elif not new[c].fillna("").astype(str).equals(old[c].fillna("").astype(str)):
            return None
    return worst


def check_tables(revision):
    ok = True
    for path in sorted((DATA / "results").glob("*.csv")):
        old = published(path.name, revision)
        if old is None:
            print(f"  not in git  {path.name}")
            continue
        d = difference(pd.read_csv(path), old)
        limit = 0.02 if path.name in RETRAINED else 0.001
        good = d is not None and d <= limit
        ok &= good
        print(f"  {'ok       ' if good else 'DIFFERENT'}  {path.name:34s}",
              "other rows or columns" if d is None else f"largest difference {d:.6f} (limit {limit})")
    return ok


def main():
    revision = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
    try:
        found = subprocess.run(["git", "cat-file", "-e", f"{revision}:pugan/results/summary.csv"],
                               cwd=DATA.parent, capture_output=True).returncode == 0
    except FileNotFoundError:
        found = False
    if not found:
        sys.exit("The published tables are read from git. Please obtain the repository with git clone.")
    print("Images")
    images = check_images()
    print(f"\nTables, compared with {revision}")
    tables = check_tables(revision)
    print("\nEverything agrees with the published version, except for the missing images above, if any."
          if images and tables else "\nSome files are different.")
    sys.exit(not (images and tables))


if __name__ == "__main__":
    main()
