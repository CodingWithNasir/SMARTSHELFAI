from pathlib import Path
import sys
import numpy as np
import pandas as pd
from core import LABELS


def compare(df):
    if "split" in df and not df["split"].eq("val").all():
        raise ValueError("Use only validation rows for cutoff selection.")
    if not df.label.isin([0, 1, 2]).all():
        raise ValueError("Labels must be 0, 1 or 2.")
    scores = df[LABELS].to_numpy(dtype=float)
    if len(df) == 0 or (scores < 0).any() or (scores > 1).any() or not np.allclose(scores.sum(axis=1), 1):
        raise ValueError("Expected three normalised scores per validation image.")
    y = df.label.to_numpy()
    pred = scores.argmax(axis=1)
    rows = []
    for cutoff in [.5, .6, .7, .8]:
        keep = scores.max(axis=1) >= cutoff
        rows.append(dict(cutoff=cutoff, accepted=int(keep.sum()), coverage=keep.mean(),
                         accepted_accuracy=(pred[keep] == y[keep]).mean() if keep.any() else None,
                         spoiled_as_fresh=int((keep & (y == 2) & (pred == 0)).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("reports")
    source = folder if folder.suffix.lower() == ".csv" else folder / "validation.csv"
    try:
        table = compare(pd.read_csv(source))
        print(table.fillna("N/A").to_string(index=False))
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        raise SystemExit(f"Cannot compare {source}. Supply validation.csv from fit. {exc}")
