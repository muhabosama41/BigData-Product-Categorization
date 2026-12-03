"""
Build data/train.parquet and data/validation.parquet from the
Amazon Reviews 2023 ITEM METADATA (McAuley-Lab/Amazon-Reviews-2023).

Note: we need the *item metadata* files (meta_<Category>.jsonl), not the reviews.

The output keeps the exact same two-column schema as the old dataset
(`input`, `target`), so the Spark scripts (03-06) work without changes:

    input : "Classify product:\\nTitle: ...\\nStore: ...\\nManufacturer: ..."
    target: JSON with details_Brand and L0_category ... L4_category
            (L0..L4 come from the product's `categories` list)

Design for a 16 GB laptop and a flaky connection:
  * Files are streamed line by line - nothing is loaded fully in memory.
  * If the connection drops, the download RESUMES from the same byte (HTTP Range)
    instead of starting the category again.
  * Every finished category is saved in data/_parts/. If the script stops (or you add
    more categories later), run it again and finished categories are skipped.
  * Only the needed fields are kept (no images / descriptions / features).
  * A per-category cap stops reading early, so big files are not fully downloaded.
  * Exact duplicate products are dropped, and the train/validation split is
    decided by a hash of the product text, so identical text can never land on
    both sides (no leakage).

Examples:
  python download_data.py                       # default: 9 categories, 700k each
  python download_data.py --cap 800000          # take more per category
  python download_data.py --categories Home_and_Kitchen Automotive --cap 3000000
  python download_data.py --local-dir raw_meta  # read meta_<Category>.jsonl[.gz] from a local folder
  python download_data.py --import-old          # keep what an interrupted OLD run already downloaded
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ID = "McAuley-Lab/Amazon-Reviews-2023"

DEFAULT_CATEGORIES = [
    "Home_and_Kitchen",
    "Automotive",
    "Electronics",
    "Sports_and_Outdoors",
    "Tools_and_Home_Improvement",
    "Toys_and_Games",
    "Patio_Lawn_and_Garden",
    "Office_Products",
    "Health_and_Household",
]

LEVELS = ["L0_category", "L1_category", "L2_category", "L3_category", "L4_category"]
SCHEMA = pa.schema([("input", pa.string()), ("target", pa.string())])
ROW_GROUP_SIZE = 50_000
MIN_TOTAL_ROWS = 5_000_000
MAX_RESUMES = 30  # reconnect attempts (in a row, without progress) before giving up

_WHITESPACE = re.compile(r"\s+")


# ----------------------------------------------------------------------------
# Record conversion
# ----------------------------------------------------------------------------
def clean(text):
    """Collapse whitespace/newlines so the regex extraction in 04 stays safe."""
    if text is None:
        return ""
    return _WHITESPACE.sub(" ", str(text)).strip()


def parse_details(raw):
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip().startswith("{"):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def convert_record(rec, fallback_main_category=False):
    """Return (input_text, target_json, l0) or None when the record is unusable."""
    title = clean(rec.get("title"))
    if not title:
        return None

    raw_cats = rec.get("categories")
    cats = []
    if isinstance(raw_cats, list):
        cats = [clean(c) for c in raw_cats if clean(c)]
    if not cats and fallback_main_category:
        main = clean(rec.get("main_category"))
        if main:
            cats = [main]
    if not cats:
        return None

    details = parse_details(rec.get("details"))
    store = clean(rec.get("store"))
    manufacturer = clean(details.get("Manufacturer"))
    brand = clean(details.get("Brand")) or None

    target = {"details_Brand": brand}
    for i, level in enumerate(LEVELS):
        target[level] = cats[i] if i < len(cats) else None

    text = (
        "Classify product:\n"
        f"Title: {title}\n"
        f"Store: {store}\n"
        f"Manufacturer: {manufacturer}"
    )
    return text, json.dumps(target, ensure_ascii=False), cats[0]


def text_hash(text):
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


# ----------------------------------------------------------------------------
# Reading the source files
# ----------------------------------------------------------------------------
def find_remote_file(category, token):
    from huggingface_hub import list_repo_files

    files = list_repo_files(REPO_ID, repo_type="dataset", token=token)
    wanted = f"meta_{category}."
    for name in files:
        base = name.rsplit("/", 1)[-1]
        if base.startswith(wanted) and base.endswith((".jsonl", ".jsonl.gz")):
            return name
    meta_files = sorted(f for f in files if "meta_" in f.rsplit("/", 1)[-1])
    raise FileNotFoundError(
        f"No metadata file for '{category}' in {REPO_ID}. Metadata files found: {meta_files[:60]}"
    )


def remote_lines(filename, token):
    """Yield the lines (bytes) of a remote file; after a dropped connection, resume at the same byte."""
    import requests
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(REPO_ID, filename, repo_type="dataset")
    base_headers = {"Authorization": f"Bearer {token}"} if token else {}

    if filename.endswith(".gz"):  # gzip streams cannot be resumed in the middle
        with requests.get(url, headers=base_headers, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            with gzip.GzipFile(fileobj=response.raw) as handle:
                yield from handle
        return

    offset = 0  # bytes of COMPLETE lines already handed out
    failures = 0
    while True:
        headers = dict(base_headers)
        if offset:
            headers["Range"] = f"bytes={offset}-"
        buffer = b""
        progressed = False
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                if offset and response.status_code != 206:
                    raise RuntimeError("The server ignored the Range header, cannot resume")
                for chunk in response.iter_content(chunk_size=1 << 20):
                    buffer += chunk
                    *lines, buffer = buffer.split(b"\n")
                    for line in lines:
                        offset += len(line) + 1
                        progressed = True
                        yield line
            if buffer.strip():
                yield buffer
            return
        except (GeneratorExit, KeyboardInterrupt):
            raise
        except Exception as exc:
            failures = 1 if progressed else failures + 1
            if failures > MAX_RESUMES:
                raise
            wait = min(60, 5 * failures)
            print(
                f"    connection problem ({type(exc).__name__}); resuming from "
                f"{offset / 1e9:.2f} GB in {wait}s (try {failures}/{MAX_RESUMES})",
                flush=True,
            )
            time.sleep(wait)


def local_lines(directory, category):
    for ext in (".jsonl", ".jsonl.gz"):
        path = os.path.join(directory, f"meta_{category}{ext}")
        if os.path.exists(path):
            opener = gzip.open if ext.endswith(".gz") else open
            with opener(path, "rb") as handle:
                yield from handle
            return
    raise FileNotFoundError(f"meta_{category}.jsonl(.gz) not found in {directory}")


# ----------------------------------------------------------------------------
# Per-category processing
# ----------------------------------------------------------------------------
def process_category(category, args, seen, token):
    """Read one category and return (rows, stats, hashes). rows = list of (is_val, text, target, l0)."""
    rows = []
    local_seen = set()
    stats = Counter()
    val_cut = int(args.val_fraction * 10_000)
    started = time.time()

    if args.local_dir:
        lines = local_lines(args.local_dir, category)
    else:
        lines = remote_lines(find_remote_file(category, token), token)

    for line in lines:
        if not line.strip():
            continue
        stats["read"] += 1
        if stats["read"] % 100_000 == 0:
            print(
                f"    {category}: read {stats['read']:,} / kept {len(rows):,} "
                f"({(time.time() - started) / 60:.1f} min)",
                flush=True,
            )
        try:
            rec = json.loads(line)
        except ValueError:
            stats["bad_json"] += 1
            continue
        converted = convert_record(rec, args.fallback_main_category)
        if converted is None:
            stats["no_title_or_categories"] += 1
            continue
        text, target, l0 = converted
        h = text_hash(text)
        if h in seen or h in local_seen:
            stats["duplicate"] += 1
            continue
        local_seen.add(h)
        rows.append(((h % 10_000) < val_cut, text, target, l0))
        if len(rows) >= args.cap:
            stats["stopped_at_cap"] = 1
            break
    return rows, stats, local_seen


# ----------------------------------------------------------------------------
# Saving / resuming
# ----------------------------------------------------------------------------
def part_paths(parts_dir, category):
    base = os.path.join(parts_dir, category)
    return base + ".train.parquet", base + ".val.parquet", base + ".done.json"


def write_part(path, inputs, targets):
    tmp = path + ".tmp"
    with pq.ParquetWriter(tmp, SCHEMA) as writer:
        for start in range(0, len(inputs), 200_000):
            table = pa.table(
                {"input": inputs[start:start + 200_000], "target": targets[start:start + 200_000]},
                schema=SCHEMA,
            )
            writer.write_table(table, row_group_size=ROW_GROUP_SIZE)
    os.replace(tmp, path)


def settings_of(args):
    return {"cap": args.cap, "fallback": args.fallback_main_category, "val_fraction": args.val_fraction}


def load_finished_part(parts_dir, category, args):
    """Return the saved summary of a finished category, or None if it must be (re)built."""
    train_path, val_path, done_path = part_paths(parts_dir, category)
    if not (os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(done_path)):
        return None
    try:
        with open(done_path) as handle:
            info = json.load(handle)
    except ValueError:
        return None
    if info.get("settings") != settings_of(args):
        print(f"[{category}] saved part was built with other settings -> rebuilding", flush=True)
        return None
    return info


def merge_parts(paths, out_path):
    tmp = out_path + ".merge"  # never ".tmp": an old interrupted run may have left files with that name
    total = 0
    with pq.ParquetWriter(tmp, SCHEMA) as writer:
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=ROW_GROUP_SIZE):
                writer.write_table(pa.Table.from_batches([batch], schema=SCHEMA))
                total += batch.num_rows
    os.replace(tmp, out_path)
    return total


IMPORTED_NAME = "_imported_old_run"
REMAINING_AFTER_OLD_RUN = ["Toys_and_Games", "Patio_Lawn_and_Garden", "Office_Products"]


def import_old_run(args, parts_dir, seen, l0_counts):
    """Reuse the two files that an interrupted run of the OLD script left behind
    (data/train.parquet.tmp and data/validation.parquet.tmp).

    They are COPIED into data/_parts/ (the originals are not touched), and their products are
    remembered so the categories downloaded now never repeat them."""
    t_path, v_path, d_path = part_paths(parts_dir, IMPORTED_NAME)
    info = None
    if os.path.exists(d_path):
        try:
            with open(d_path) as handle:
                info = json.load(handle)
        except ValueError:
            info = None

    if info is None:
        sources = [os.path.join(args.out, "train.parquet.tmp"),
                   os.path.join(args.out, "validation.parquet.tmp")]
        counts = []
        for src in sources:
            if not os.path.exists(src):
                sys.exit(f"--import-old: '{src}' was not found.")
            try:
                parquet = pq.ParquetFile(src)
                if parquet.schema_arrow.names != ["input", "target"]:
                    raise ValueError(f"unexpected columns {parquet.schema_arrow.names}")
                counts.append(parquet.metadata.num_rows)
            except Exception as exc:
                sys.exit(f"--import-old: '{src}' cannot be read ({exc}).")
        for src, dst in zip(sources, (t_path, v_path)):
            shutil.copyfile(src, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        info = {"train": counts[0], "validation": counts[1], "kept": sum(counts)}

    need_l0 = "l0" not in info
    l0 = Counter()
    for path in (t_path, v_path):
        columns = ["input", "target"] if need_l0 else ["input"]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000, columns=columns):
            data = batch.to_pydict()
            seen.update(text_hash(text) for text in data["input"])
            if need_l0:
                for target in data["target"]:
                    l0[json.loads(target).get("L0_category") or "Unknown"] += 1
    if need_l0:
        info["l0"] = dict(l0)
        with open(d_path, "w") as handle:  # written last = "the import is complete"
            json.dump(info, handle)
    l0_counts.update(info["l0"])
    print(f"[old run] imported {info['train']:,} training + {info['validation']:,} validation products "
          f"(no download needed)", flush=True)
    return t_path, v_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", nargs="+", default=None,
                        help="Amazon category names, e.g. Home_and_Kitchen Automotive "
                             "(default: the 9 default categories, or only Toys_and_Games, "
                             "Patio_Lawn_and_Garden, Office_Products when --import-old is used)")
    parser.add_argument("--cap", type=int, default=700_000,
                        help="Max valid products per category (default 700000)")
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="Share of products that goes to validation (default 0.2)")
    parser.add_argument("--out", default="data", help="Output folder (default: data)")
    parser.add_argument("--local-dir", default=None,
                        help="Read meta_<Category>.jsonl(.gz) from this folder instead of Hugging Face")
    parser.add_argument("--fallback-main-category", action="store_true",
                        help="If a product has no `categories`, use its `main_category` as L0")
    parser.add_argument("--delete-parts", action="store_true",
                        help="Delete data/_parts/ after merging (by default they are kept, so adding "
                             "categories or re-running later does not download everything again)")
    parser.add_argument("--import-old", action="store_true",
                        help="Reuse data/train.parquet.tmp and data/validation.parquet.tmp left by an "
                             "interrupted run of the OLD script (the first 5 default categories), "
                             "so only the remaining categories are downloaded")
    args = parser.parse_args()
    if args.categories is None:
        args.categories = REMAINING_AFTER_OLD_RUN if args.import_old else DEFAULT_CATEGORIES

    token = os.environ.get("HF_TOKEN")
    parts_dir = os.path.join(args.out, "_parts")
    os.makedirs(parts_dir, exist_ok=True)
    train_path = os.path.join(args.out, "train.parquet")
    val_path = os.path.join(args.out, "validation.parquet")

    seen = set()
    l0_counts = Counter()
    started = time.time()
    train_parts, val_parts = [], []

    if args.import_old:
        old_train, old_val = import_old_run(args, parts_dir, seen, l0_counts)
        train_parts.append(old_train)
        val_parts.append(old_val)

    for category in args.categories:
        t_path, v_path, d_path = part_paths(parts_dir, category)
        info = load_finished_part(parts_dir, category, args)

        if info is not None:
            print(f"[{category}] already done ({info['kept']:,} products) -> skipping", flush=True)
            for path in (t_path, v_path):  # remember them so later categories do not repeat them
                inputs = pq.read_table(path, columns=["input"]).column("input").to_pylist()
                seen.update(text_hash(t) for t in inputs)
            l0_counts.update(info["l0"])
        else:
            print(f"[{category}] starting", flush=True)
            for attempt in range(1, 4):
                try:
                    rows, stats, local_seen = process_category(category, args, seen, token)
                    break
                except FileNotFoundError:
                    raise
                except Exception as exc:  # last resort: restart this category from scratch
                    print(f"    attempt {attempt} failed: {exc}", flush=True)
                    if attempt == 3:
                        raise
                    time.sleep(10 * attempt)

            seen |= local_seen
            cat_l0 = Counter(row[3] for row in rows)
            write_part(t_path, [r[1] for r in rows if not r[0]], [r[2] for r in rows if not r[0]])
            write_part(v_path, [r[1] for r in rows if r[0]], [r[2] for r in rows if r[0]])
            with open(d_path, "w") as handle:  # written last = "this category is complete"
                json.dump({"kept": len(rows), "l0": dict(cat_l0), "settings": settings_of(args)}, handle)
            l0_counts.update(cat_l0)
            print(
                f"[{category}] read {stats['read']:,} | kept {len(rows):,} | "
                f"no title/categories {stats['no_title_or_categories']:,} | "
                f"duplicates {stats['duplicate']:,} | bad json {stats['bad_json']:,} | "
                f"{'stopped at cap' if stats['stopped_at_cap'] else 'whole file read'}",
                flush=True,
            )
            del rows

        train_parts.append(t_path)
        val_parts.append(v_path)

    print("\nMerging the categories into train.parquet / validation.parquet ...", flush=True)
    n_train = merge_parts(train_parts, train_path)
    n_val = merge_parts(val_parts, val_path)
    if args.delete_parts:
        shutil.rmtree(parts_dir, ignore_errors=True)

    print("\n================ SUMMARY ================")
    print(f"Training records:   {n_train:,}")
    print(f"Validation records: {n_val:,}")
    print(f"TOTAL records:      {n_train + n_val:,}   (this run took {(time.time() - started) / 60:.1f} min)")
    print(f"Distinct L0 categories: {len(l0_counts)}")
    for name, count in l0_counts.most_common(10):
        print(f"  {name}: {count:,}")

    if args.import_old:
        print("\nNote: data/train.parquet.tmp and data/validation.parquet.tmp (the old run) were only "
              "copied, not changed. Keep them until you are happy with the result, then delete them.")

    if n_train + n_val < MIN_TOTAL_ROWS:
        print(
            f"\nWARNING: total is below {MIN_TOTAL_ROWS:,}. Raise --cap, add more categories, "
            "or try --fallback-main-category (many products have an empty `categories` list)."
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
