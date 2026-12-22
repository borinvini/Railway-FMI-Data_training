"""Read-only check: do the preprocessed 101 files belong to the requested station?

The 101 files carry no station column, so the station is recovered by joining
(trainNumber, departureDate, differenceInMinutes) of a few sampled months with
the raw data/input/matched_data_flat_<month>.parquet, which has stationShortCode.
The target station matches every row (share 1.0); any other station matches
only the rows where a train happened to have the same delay there.

Usage (repo root):  python -X utf8 -I .claude/skills/roihu-station-run/check_station.py ROI
Exit 0 = PASS, 1 = FAIL, 2 = bad usage.
"""
import glob
import os
import sys

import pandas as pd

TRAINING_READY = "data/output/101-preprocessed_training_ready"
RAW_INPUT = "data/input"
EXPECTED_FILES = 96
MIN_SHARE = 0.95
MIN_GAP = 0.30
KEYS = ["trainNumber", "departureDate", "differenceInMinutes"]


def month_of(path):
    stem = os.path.basename(path).replace(".parquet", "")
    return stem[-7:]  # YYYY_MM


def fingerprint(month_file, station):
    month = month_of(month_file)
    raw_path = os.path.join(RAW_INPUT, f"matched_data_flat_{month}.parquet")
    if not os.path.exists(raw_path):
        return None, f"{month}: raw file {raw_path} not found"
    ready = pd.read_parquet(month_file, columns=KEYS).dropna(subset=["differenceInMinutes"])
    raw = pd.read_parquet(raw_path, columns=KEYS + ["stationShortCode"]).dropna(
        subset=["differenceInMinutes"])
    for frame in (ready, raw):
        frame["departureDate"] = frame["departureDate"].astype(str).str[:10]
    ready = ready.drop_duplicates(KEYS)
    if ready.empty:
        return None, f"{month}: no rows with a delay to fingerprint"
    merged = ready.merge(raw.drop_duplicates(KEYS + ["stationShortCode"]), on=KEYS)
    share = (merged.groupby("stationShortCode").size() / len(ready)).sort_values(ascending=False)
    return share, None


def main(argv):
    if len(argv) != 2:
        print("usage: check_station.py <STATION_CODE>", file=sys.stderr)
        return 2
    station = argv[1].strip().upper()

    files = sorted(glob.glob(os.path.join(TRAINING_READY, "training_ready_*.parquet")))
    problems = []
    if len(files) != EXPECTED_FILES:
        problems.append(f"{len(files)} files in {TRAINING_READY}, expected {EXPECTED_FILES}")
    if not files:
        print(f"FAIL: no files in {TRAINING_READY}")
        return 1

    rows = [len(pd.read_parquet(f, columns=["trainDisrupted"])) for f in files]
    rate_num = sum(pd.read_parquet(f, columns=["trainDisrupted"])["trainDisrupted"].sum() for f in files)
    print(f"files {len(files)} ({month_of(files[0])} -> {month_of(files[-1])}) | "
          f"rows {sum(rows)} | per month min/max {min(rows)}/{max(rows)} | "
          f"trainDisrupted rate {rate_num / sum(rows):.3f}")

    for f in (files[0], files[len(files) // 2], files[-1]):
        share, err = fingerprint(f, station)
        month = month_of(f)
        if err:
            problems.append(err)
            print(f"  {month}: {err}")
            continue
        top = share.head(3)
        own = float(share.get(station, 0.0))
        runner_up = float(share.drop(station, errors="ignore").max()) if len(share) else 0.0
        print(f"  {month}: best {', '.join(f'{k} {v:.3f}' for k, v in top.items())} | "
              f"{station} {own:.3f}, runner-up {runner_up:.3f}")
        if own < MIN_SHARE or own - runner_up < MIN_GAP:
            problems.append(f"{month}: {station} share {own:.3f} (needs >= {MIN_SHARE}, "
                            f"gap >= {MIN_GAP} over {runner_up:.3f})")

    if problems:
        print(f"FAIL: the 101 files do NOT belong to {station}:")
        for p in problems:
            print("  -", p)
        return 1
    print(f"PASS: the 101 files belong to {station}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
