"""Plan a grouped split without modifying the source. Copy only on explicit request."""
from pathlib import Path
import argparse
import shutil
import hashlib
import numpy as np
import pandas as pd
from core import decode, FOLDERS, FRUITS, LABELS

SPLITS = ["train", "val", "test"]


def inventory(raw=False):
    seen, groups, rows = {}, {}, []
    for split in (["raw"] if raw else SPLITS):
        for entry in Path("data", split).glob("*"):
            if not entry.name.startswith(".") and entry.name not in FOLDERS:
                raise ValueError(f"Unexpected path {entry}. Expected subfolders {FOLDERS}.")
        for label, category in enumerate(FOLDERS):
            folder = Path("data", split, category)
            for p in sorted(folder.glob("*")):
                if p.name.startswith("."):
                    continue
                if p.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not p.is_file():
                    raise ValueError(f"Unexpected entry {p}. Keep only image files here.")
                fruit, _, rest = p.stem.partition("_")
                group = rest.split("_")[0].lower()
                if fruit not in FRUITS or not group.isalnum():
                    raise ValueError(f"Use apple_001_front.jpg style names for {p}")
                if groups.setdefault((fruit, group), split) != split:
                    raise ValueError(f"Fruit appears across splits at {p}")
                try:
                    digest = hashlib.sha256(decode(p.read_bytes()).tobytes()).hexdigest()
                except Exception as exc:
                    raise ValueError(f"Invalid image {p}: {exc}") from exc
                if digest in seen:
                    raise ValueError(f"Duplicate image {p} and {seen[digest]}")
                seen[digest] = p
                rows.append([p.as_posix(), split, fruit, group, label, digest])
    if raw and not rows:
        raise ValueError("Empty dataset. Add fresh, slightly_spoiled and spoiled photos. See README.md.")
    return pd.DataFrame(rows, columns=["path", "split", "fruit", "group", "label", "digest"])


def audit(manifest=None):
    """Inspect current files in place. Only write a manifest when explicitly requested."""
    df = inventory()
    if manifest is not None:
        with Path(manifest).open("x", newline="", encoding="utf-8") as out:
            df.assign(label_name=df.label.map(dict(enumerate(LABELS)))).to_csv(out, index=False)
    fruits = sorted(df.fruit.unique()) or FRUITS
    counts = df.groupby(["split", "fruit", "label"]).size()
    missing = []
    print("Split / fruit  |  " + "  |  ".join(LABELS))
    for split in SPLITS:
        for fruit in fruits:
            values = [counts.get((split, fruit, i), 0) for i in range(3)]
            print(f"{split} / {fruit}  |  " + "  |  ".join(map(str, values)))
            for i, count in enumerate(values):
                if not count:
                    missing.append(f"data/{split}/{FOLDERS[i]} ({fruit})")
    if missing:
        raise ValueError("Missing labelled photos:\n" + "\n".join(missing))
    return df


def plan(df):
    rng = np.random.default_rng(42)
    for fruit, part in df.groupby("fruit"):
        counts = pd.crosstab(part.group, part.label).reindex(columns=range(3), fill_value=0)
        if ((counts > 0).sum() < 3).any():
            raise ValueError(f"Need at least three independent groups per label for {fruit}.")
        weights = counts.to_numpy()
        target = np.outer([.7, .15, .15], weights.sum(axis=0))
        best, cost = None, np.inf
        # Minimise class imbalance while assigning every specimen as a unit.
        for _ in range(250):
            totals = np.zeros_like(target)
            assignment = {}
            for i in rng.permutation(len(weights)):
                delta = ((totals + weights[i] - target)**2 - (totals - target)**2) / target
                j = delta.sum(axis=1).argmin()
                totals[j] += weights[i]
                assignment[counts.index[i]] = SPLITS[j]
            error = (((totals - target)**2) / target).sum()
            if totals.min() > 0 and error < cost:
                best, cost = assignment, error
        if best is None:
            raise ValueError(f"Cannot balance {fruit}. Add independent groups or split manually.")
        df.loc[part.index, "split"] = part.group.map(best)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--copy", action="store_true")
    args = parser.parse_args()
    table = plan(inventory(raw=True))
    table.to_csv("split_plan.csv", index=False)
    print(table.groupby(["fruit", "split", "label"]).size())
    if args.copy:
        if any(not p.name.startswith(".") for s in SPLITS for p in Path("data", s).rglob("*") if p.is_file()):
            raise SystemExit("Destination contains files. Preserve existing splits and use audit.")
        for row in table.itertuples():
            dst = Path("data", row.split, FOLDERS[row.label])
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(row.path, dst / Path(row.path).name)
        audit()
