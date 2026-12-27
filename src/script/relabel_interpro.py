"""Migrate the 16 released InterPro splits, preserving original files and split order."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from interpro_sifts import PREFIX, Sifts

FIELDS = ("binding_label", "activesite_label", "conservedsite_label", "repeat_label")
SPLITS = ("train", "validation", "fold_test", "superfamily_test")


def migrate(source, field, mapping, dest):
    rows = torch.load(source, map_location="cpu", weights_only=False)
    kept = []
    stats = Counter(rows=len(rows))
    for row in rows:
        label = mapping.label(row, row["pdb_chain"])
        if label is None:
            stats["no_mapping"] += 1
        elif not any(label):
            stats["no_overlap"] += 1
        else:
            old = list(row[field])
            if len(old) != len(label):
                raise ValueError(f"Inconsistent label length in {source}: {row['pdb_id']}")
            stats["unchanged" if old == label else "relabeled"] += 1
            row[field] = label
            kept.append(row)
    stats["kept"] = len(kept)
    if dest is not None:
        if not kept:
            raise ValueError(f"No mapped rows in {source}. Check the SIFTS release.")
        torch.save(kept, dest)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interpro_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, help="default: alongside the release")
    parser.add_argument("--download-xml", action="store_true", help="cache missing SIFTS XML from EBI")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    directory = args.interpro_dir
    output = args.output_dir or directory
    if not args.dry_run:
        output.mkdir(exist_ok=True, parents=True)
        if any(output.glob(PREFIX + "*")):
            raise FileExistsError("SIFTS files or token caches already exist. Use a fresh --output-dir.")
    mapping = Sifts(directory, args.download_xml)
    total = Counter()
    with TemporaryDirectory(dir=None if args.dry_run else output) as tmp:
        for field in FIELDS:
            for split in SPLITS:
                name = f"{field}_{split}"
                source = directory / ("processed_structured_" + name)
                dest = None if args.dry_run else Path(tmp) / (PREFIX + name)
                stats = migrate(source, field, mapping, dest)
                total.update(stats)
                print(json.dumps({"split": name, **stats}), flush=True)
        for path in Path(tmp).glob(PREFIX + "*"):
            path.rename(output / path.name)
    print(json.dumps({"split": "all", **total}))


if __name__ == "__main__":
    main()
