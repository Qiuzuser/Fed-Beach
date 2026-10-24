"""Extract the pinned PathVQA mirror without changing QA records or splits."""
import csv
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


ROOT = Path(__file__).resolve().parents[2] / 'dataset' / 'VLM/PathVQA'
EXPECTED = {"train": 19654, "validation": 6259, "test": 6719}


def main():
    plan = json.loads((ROOT / "download_plan.json").read_text())
    image_dir = ROOT / "images"
    annotation_dir = ROOT / "annotations"
    image_dir.mkdir(exist_ok=True)
    annotation_dir.mkdir(exist_ok=True)
    inventory = {}
    split_hashes = {}
    report = {"source": "https://huggingface.co/datasets/flaviagiammarino/path-vqa",
              "revision": plan[0]["revision"], "splits": {}}
    for split, expected in EXPECTED.items():
        files = [item for item in plan
                 if item["path"].startswith(f"PathVQA/source/data/{split}-")]
        files.sort(key=lambda item: item["path"])
        rows = []
        split_hashes[split] = set()
        for item in files:
            source = ROOT.parent / item["path"]
            assert source.stat().st_size == item["expected"]["size_bytes"], source
            assert hashlib.sha256(source.read_bytes()).hexdigest() == item["expected"]["sha256"], source
            for batch in pq.ParquetFile(source).iter_batches(batch_size=64):
                for record in batch.to_pylist():
                    raw = record["image"]["bytes"]
                    digest = hashlib.sha256(raw).hexdigest()
                    image_path = image_dir / (digest + ".jpg")
                    if digest not in inventory:
                        with Image.open(io.BytesIO(raw)) as image:
                            image.load()
                            assert image.format == "JPEG", image.format
                            width, height = image.size
                            mode = image.mode
                        if image_path.exists():
                            assert hashlib.sha256(image_path.read_bytes()).hexdigest() == digest
                        else:
                            image_path.write_bytes(raw)
                        inventory[digest] = {"image": str(image_path.relative_to(ROOT)),
                                             "sha256": digest, "bytes": len(raw),
                                             "width": width, "height": height, "mode": mode}
                    split_hashes[split].add(digest)
                    rows.append({"qid": f"{split}_{len(rows):06d}",
                                 "image": str(image_path.relative_to(ROOT)),
                                 "image_sha256": digest,
                                 "question": record["question"], "answer": record["answer"],
                                 "source_image_path": record["image"]["path"],
                                 "source_shard": source.name})
        assert len(rows) == expected, (split, len(rows), expected)
        (annotation_dir / f"{split}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
        report["splits"][split] = {"qa_records": len(rows), "image_files": len(split_hashes[split])}
        print(split, report["splits"][split], flush=True)
    report.update(qa_records=sum(EXPECTED.values()), image_files=len(inventory),
                  missing_images=0, decode_errors=0,
                  original_split_preserved=True, qa_records_removed_by_this_script=0,
                  note="Upstream mirror removes duplicate QA triplets and normalizes text. "
                       "Identical image bytes share one file here; all mirror QA records are retained.")
    report["image_bytes_overlap_between_splits"] = {
        f"{a}/{b}": len(split_hashes[a] & split_hashes[b])
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]}
    with (ROOT / "image_inventory.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=["image", "sha256", "bytes", "width", "height", "mode"])
        writer.writeheader()
        writer.writerows(inventory[key] for key in sorted(inventory))
    (ROOT / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
