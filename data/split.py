import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

try:
    from config import DATASETS, DEV_PERCENTAGE, SEED
except ImportError:  # imported as part of the `data` package
    from data.config import DATASETS, DEV_PERCENTAGE, SEED

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FULL_PATH = PROCESSED_DIR / "full_dataset.jsonl"
DEV_PATH = PROCESSED_DIR / "dev.jsonl"
TEST_PATH = PROCESSED_DIR / "test.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def drop_exact_duplicates(rows: list[dict], name: str) -> list[dict]:
    """Keep the first of any rows whose fields all match, ignoring task_id."""
    seen: dict[str, str] = {}
    kept = []
    for row in rows:
        key = json.dumps({k: v for k, v in row.items() if k != "task_id"}, sort_keys=True)
        if key in seen:
            print(f"{name}: dropping {row['task_id']} (exact duplicate of {seen[key]})")
            continue
        seen[key] = row["task_id"]
        kept.append(row)
    return kept


def build_full_dataset() -> list[dict]:
    full = []
    for name in DATASETS:
        rows = drop_exact_duplicates(load_jsonl(RAW_DIR / f"{name}.jsonl"), name)
        for row in rows:
            row["source_dataset"] = name
            row["universal_task_id"] = f"{name}/{row['task_id']}"
            full.append(row)

    duplicates = [i for i, c in Counter(r["universal_task_id"] for r in full).items() if c > 1]
    if duplicates:
        raise ValueError(f"universal_task_id is not unique: {duplicates[:5]}")
    return full


def stratum(row: dict) -> tuple[str, str]:
    return row["source_dataset"], str(row.get("bug_type", "unknown"))


def dev_counts_per_stratum(sizes: dict, dev_fraction: float) -> dict:
    """Allocate the dev quota across strata with the largest-remainder method."""
    total_dev = round(sum(sizes.values()) * dev_fraction)
    exact = {k: n * dev_fraction for k, n in sizes.items()}
    counts = {k: math.floor(v) for k, v in exact.items()}
    leftover = total_dev - sum(counts.values())
    # Ties broken by stratum key so the allocation is deterministic.
    for k in sorted(exact, key=lambda k: (-(exact[k] - counts[k]), k))[:leftover]:
        counts[k] += 1
    return counts


def split(rows: list[dict], dev_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    strata = defaultdict(list)
    for row in rows:
        strata[stratum(row)].append(row)

    counts = dev_counts_per_stratum({k: len(v) for k, v in strata.items()}, dev_fraction)

    dev_ids = set()
    for key in sorted(strata):
        group = strata[key][:]
        rng.shuffle(group)
        dev_ids.update(r["universal_task_id"] for r in group[: counts[key]])

    # Keep the full-dataset order inside each split.
    dev = [r for r in rows if r["universal_task_id"] in dev_ids]
    test = [r for r in rows if r["universal_task_id"] not in dev_ids]
    return dev, test


def print_summary(full: list[dict], dev: list[dict], test: list[dict]) -> None:
    print(f"full: {len(full)} rows -> {FULL_PATH}")
    print(f"dev:  {len(dev)} rows -> {DEV_PATH}")
    print(f"test: {len(test)} rows -> {TEST_PATH}\n")
    dev_c = Counter(stratum(r) for r in dev)
    test_c = Counter(stratum(r) for r in test)
    print(f"{'source':<11}{'bug_type':<18}{'dev':>5}{'test':>6}")
    for key in sorted(set(dev_c) | set(test_c)):
        print(f"{key[0]:<11}{key[1]:<18}{dev_c[key]:>5}{test_c[key]:>6}")


def main() -> None:
    full = build_full_dataset()
    write_jsonl(FULL_PATH, full)

    full = load_jsonl(FULL_PATH)  # split from the saved file
    dev, test = split(full, DEV_PERCENTAGE, SEED)
    assert len(dev) + len(test) == len(full)
    write_jsonl(DEV_PATH, dev)
    write_jsonl(TEST_PATH, test)

    print_summary(full, dev, test)


if __name__ == "__main__":
    main()
