"""Audit the pinned dataset without changing the downloaded Parquet files."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import io
import json

from PIL import Image
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2] / 'dataset' / 'fed-isic2019'
LABELS = [
    ("MEL", "Melanoma"),
    ("NV", "Melanocytic nevi"),
    ("BCC", "Basal cell carcinoma"),
    ("AK", "Actinic keratosis"),
    ("BKL", "Benign keratosis"),
    ("DF", "Dermatofibroma"),
    ("VASC", "Vascular lesions"),
    ("SCC", "Squamous cell carcinoma"),
]
EXPECTED = {"train": [9930, 3163, 2691, 1807, 655, 351],
            "test": [2483, 791, 672, 452, 164, 88]}


def inspect_image(row):
    encoded = row["image"]["bytes"]
    result = {"path": row["image"].get("path"),
              "center": int(row["center"]), "label": int(row["label"]),
              "encoded_sha256": hashlib.sha256(encoded).hexdigest()}
    try:
        with Image.open(io.BytesIO(encoded)) as image:
            image.load()
            rgb = image.convert("RGB")
            shape = f"{rgb.width}x{rgb.height}:RGB:".encode()
            result.update(width=image.width, height=image.height,
                          original_mode=image.mode, image_format=image.format,
                          rgb_sha256=hashlib.sha256(shape + rgb.tobytes()).hexdigest())
    except Exception as exc:
        result["decode_error"] = f"{type(exc).__name__}: {exc}"
    return result


def duplicate_report(records, key):
    groups = defaultdict(list)
    for row in records:
        if key in row:
            groups[row[key]].append(row)
    repeated = [rows for rows in groups.values() if len(rows) > 1]
    cross_split = [rows for rows in repeated if len({r["split"] for r in rows}) > 1]
    cross_center = [rows for rows in repeated if len({r["center"] for r in rows}) > 1]
    conflicts = [rows for rows in repeated if len({r["label"] for r in rows}) > 1]
    def brief(rows):
        return [{k: r[k] for k in ("split", "row_index", "path", "center", "label")}
                for r in rows]
    return {
        "unique_groups": len(groups), "duplicate_groups": len(repeated),
        "extra_records_beyond_one_per_group": sum(len(rows) - 1 for rows in repeated),
        "train_test_overlap_groups": len(cross_split),
        "cross_center_groups": len(cross_center), "label_conflict_groups": len(conflicts),
        "train_test_overlap_by_center": {
            str(c): sum(any(r["center"] == c and r["split"] == "train" for r in rows)
                        and any(r["center"] == c and r["split"] == "test" for r in rows)
                        for rows in repeated) for c in range(6)},
        "train_test_overlap_details": [brief(rows) for rows in cross_split],
        "cross_center_details": [brief(rows) for rows in cross_center],
        "label_conflict_details": [brief(rows) for rows in conflicts],
    }


def main():
    manifest = json.loads((ROOT / "download_manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Download is not complete")
    with (ROOT / "source_metadata/flamby_train_test_split.csv").open() as source:
        upstream_rows = list(csv.DictReader(source))
    upstream = {r["image"]: r for r in upstream_rows}
    records, schema, mismatches, missing = [], {}, [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for split in ("train", "test"):
            file = pq.ParquetFile(ROOT / f"data/{split}-00000-of-00001.parquet")
            schema[split] = {"rows": file.metadata.num_rows,
                             "columns": file.schema_arrow.names,
                             "arrow_schema": str(file.schema_arrow)}
            offset = 0
            for batch in file.iter_batches(batch_size=512):
                for index, row in enumerate(pool.map(inspect_image, batch.to_pylist()), offset):
                    row.update(split=split, row_index=index)
                    if row["center"] not in range(6) or row["label"] not in range(8):
                        raise ValueError("Unexpected label or client")
                    original = upstream.get(Path(row["path"] or "").stem)
                    if original is None:
                        missing.append({k: row[k] for k in ("split", "row_index", "path")})
                    else:
                        one_hot = [float(original[abbr]) for abbr, _ in LABELS]
                        if (int(original["target"]) != row["label"]
                                or int(original["center"]) != row["center"]
                                or original["fold"] != split
                                or one_hot[row["label"]] != 1.0
                                or sum(one_hot) != 1.0):
                            mismatches.append({"record": row, "reference": original})
                    records.append(row)
                offset += batch.num_rows
                if offset % 4096 == 0:
                    print(f"Audited {split}: {offset}/{file.metadata.num_rows}", flush=True)
            counts = Counter(r["center"] for r in records if r["split"] == split)
            if [counts[c] for c in range(6)] != EXPECTED[split]:
                raise ValueError("Unexpected split/client counts")
            print(f"Completed {split}: {offset} images", flush=True)

    center_stats = {}
    for c in range(6):
        local = [r for r in records if r["center"] == c]
        center_stats[str(c)] = {
            "total": len(local),
            "by_split": {s: sum(r["split"] == s for r in local) for s in EXPECTED},
            "class_counts": {str(k): sum(r["label"] == k for r in local) for k in range(8)},
            "class_counts_by_split": {
                s: {str(k): sum(r["label"] == k and r["split"] == s for r in local)
                    for k in range(8)} for s in EXPECTED},
            "classes_present": sorted({r["label"] for r in local}),
        }
    coverage = {}
    for c in range(6):
        seen = {r["label"] for r in records if r["center"] != c and r["split"] == "train"}
        target = {r["label"] for r in records if r["center"] == c}
        absent = sorted(target - seen)
        coverage[str(c)] = {
            "visible_training_classes": sorted(seen), "target_classes": sorted(target),
            "target_classes_absent_from_visible_training": absent,
            "affected_target_records": sum(r["center"] == c and r["label"] in absent for r in records),
        }
    decoded = [r for r in records if "decode_error" not in r]
    report = {
        "repository": manifest["repository"], "revision": manifest["revision"],
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_records": len(records), "split_schema": schema,
        "all_expected_split_and_client_counts_match": True,
        "label_map": {str(i): {"abbreviation": a, "name": n} for i, (a, n) in enumerate(LABELS)},
        "label_counts": {str(i): sum(r["label"] == i for r in records) for i in range(8)},
        "centers": center_stats,
        "upstream_metadata_alignment": {"matched": len(records)-len(missing)-len(mismatches),
                                        "missing": missing, "mismatches": mismatches},
        "image_validation": {
            "decoded_successfully": len(decoded),
            "decode_failures": [r for r in records if "decode_error" in r],
            "original_modes": dict(Counter(r["original_mode"] for r in decoded)),
            "formats": dict(Counter(r["image_format"] for r in decoded)),
            "short_edge_counts": dict(Counter(min(r["width"], r["height"]) for r in decoded)),
            "width_range": [min(r["width"] for r in decoded), max(r["width"] for r in decoded)],
            "height_range": [min(r["height"] for r in decoded), max(r["height"] for r in decoded)],
        },
        "duplicate_encoded_bytes": duplicate_report(records, "encoded_sha256"),
        "duplicate_decoded_rgb": duplicate_report(records, "rgb_sha256"),
        "leave_one_center_out_label_coverage": coverage,
        "limitations": [
            "Exact encoded-byte and decoded-RGB duplicates only; near-duplicates were not assessed.",
            "The Hugging Face columns do not provide patient_id or lesion_id; patient/lesion independence is not established.",
            "The repository contains no validation split; none was created or substituted during this audit.",
            "All downloaded Parquet files and the existing training code were preserved unchanged.",
        ],
    }
    (ROOT / "data_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    (ROOT / "label_mapping.json").write_text(json.dumps(report["label_map"], indent=2)+"\n")
    fields = ["split", "row_index", "path", "center", "label", "width", "height", "encoded_sha256", "rgb_sha256"]
    with (ROOT / "image_audit_index.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({"total": report["total_records"], "centers": center_stats,
                      "labels": report["label_counts"], "images": report["image_validation"],
                      "upstream_alignment": report["upstream_metadata_alignment"],
                      "duplicates": {k: {field: value for field, value in report[k].items()
                                         if not field.endswith("details")}
                                     for k in ("duplicate_encoded_bytes", "duplicate_decoded_rgb")},
                      "leave_one_center_out": coverage}, ensure_ascii=False, indent=2), flush=True)
    if len(decoded) != len(records) or missing or mismatches:
        raise SystemExit("Audit found decode or upstream metadata discrepancies; see data_audit.json")


if __name__ == "__main__":
    main()
