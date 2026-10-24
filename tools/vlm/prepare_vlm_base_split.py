#!/usr/bin/env python3
"""Create reproducible image/case-grouped VQA splits without altering source data.

Defaults to the four datasets in REQUESTED_DATASETS.md. Images stay in place;
output JSON image paths are relative to dataset/VLM. Requires numpy and Pillow.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2] / 'dataset' / 'VLM'
SPLITS = ("train", "validation", "test")
RATIOS = np.array([0.7, 0.1, 0.2])
PROTOCOL = "vlm_image_case_groups_70_10_20_v1"
CASE_RE = re.compile(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_write(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rounded_counts(n):
    # Integer arithmetic makes exact remainder ties independent of floating
    # point rounding; ties follow train, validation, test order.
    numerators = np.array([7, 1, 2], dtype=np.int64) * n
    counts = numerators // 10
    order = sorted(range(3), key=lambda i: (-int(numerators[i] % 10), i))
    for i in order[:n - int(counts.sum())]:
        counts[i] += 1
    return counts


def load_records():
    records, sources = [], {}

    def read(rel):
        path = ROOT / rel
        data = path.read_bytes()
        sources[rel] = {"path": rel, "bytes": len(data), "sha256": digest(data)}
        return data.decode("utf-8-sig")

    def add(dataset, split, source, index, row, image, question, answer,
            question_type="unknown", organ="unknown", modality="unknown", case_ids=()):
        if not isinstance(question, str) or not question.strip() or answer is None:
            raise ValueError(f"Invalid QA: {source}:{index}")
        answer_type = str(row.get("answer_type", "")).strip().upper()
        if answer_type not in ("OPEN", "CLOSED"):
            answer_type = "CLOSED" if str(answer).strip().lower() in ("yes", "no") else "OPEN"
        records.append({
            "id": f"{dataset}:{split}:{index:06d}", "dataset": dataset,
            "image": image, "question": question, "answer": str(answer),
            "answer_type": answer_type, "question_type": question_type,
            "organ": organ, "modality": modality, "case_ids": sorted(set(case_ids)),
            "original_split": split, "source_annotation": source,
            "source_row_index": index, "source_record": row,
        })

    for split in SPLITS:
        source = f"SLAKE/english/{split}.json"
        for index, row in enumerate(json.loads(read(source))):
            if row["q_lang"] != "en":
                raise ValueError("SLAKE English input contains another language")
            add("SLAKE-EN", split, source, index, row, "SLAKE/imgs/" + row["img_name"],
                row["question"], row["answer"], row["content_type"], row["location"], row["modality"])

    source = "VQA-RAD/source/VQA_RAD Dataset Public.json"
    for index, row in enumerate(json.loads(read(source))):
        split = "test" if row["phrase_type"].startswith("test_") else "train"
        case_ids = [m.lower() for m in CASE_RE.findall(str(row.get("image_case_url", "")))]
        add("VQA-RAD", split, source, index, row, "VQA-RAD/images/" + row["image_name"],
            row["question"], row["answer"], row["question_type"].strip(), row["image_organ"],
            case_ids=case_ids)

    specs = {
        "train": ("ImageClef-2019-VQA-Med-Training", "All_QA_Pairs_train.txt", "Train_images", "train"),
        "validation": ("ImageClef-2019-VQA-Med-Validation", "All_QA_Pairs_val.txt", "Val_images", "val"),
        "test": ("VQAMed2019Test", "VQAMed2019_Test_Questions_w_Ref_Answers.txt", "VQAMed2019_Test_Images", "test"),
    }
    for split, (folder, annotation, images, suffix) in specs.items():
        base = f"VQA-Med-2019/original/{folder}"
        categories = {}
        if split != "test":
            for number, category in enumerate(("Modality", "Plane", "Organ", "Abnormality"), 1):
                catfile = f"{base}/QAPairsByCategory/C{number}_{category}_{suffix}.txt"
                for line in read(catfile).splitlines():
                    if line.strip():
                        categories[tuple(line.split("|", 2))] = category.lower()
        source = f"{base}/{annotation}"
        for index, line in enumerate(read(source).splitlines()):
            if not line.strip():
                continue
            if split == "test":
                image_id, category, question, answer = line.split("|", 3)
                category = category.strip().lower()
            else:
                image_id, question, answer = line.split("|", 2)
                category = categories[(image_id, question, answer)]
            row = {"image_id": image_id, "question": question, "answer": answer, "category": category}
            add("VQA-Med-2019", split, source, index, row, f"{base}/{images}/{image_id}.jpg",
                question, answer, category)

    for split in SPLITS:
        source = f"PathVQA/annotations/{split}.json"
        for index, row in enumerate(json.loads(read(source))):
            add("PathVQA", split, source, index, row, "PathVQA/" + row["image"], row["question"], row["answer"])

    return records, sources


def image_audit(records, sources):
    known = {}
    for rel, prefix in (("image_inventory.csv", ""), ("PathVQA/image_inventory.csv", "PathVQA/")):
        path = ROOT / rel
        data = path.read_bytes()
        sources[rel] = {"path": rel, "bytes": len(data), "sha256": digest(data)}
        for row in csv.DictReader(io.StringIO(data.decode())):
            known[prefix + row.get("path", row.get("image"))] = row["sha256"]
    paths = sorted({row["image"] for row in records})

    def inspect(rel):
        content = (ROOT / rel).read_bytes()
        file_hash = digest(content)
        if file_hash != known[rel]:
            raise ValueError(f"Image differs from downloaded inventory: {rel}")
        with Image.open(io.BytesIO(content)) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.load()
            width, height = image.size
            pixel_hash = digest(f"RGB:{width}:{height}:".encode() + image.tobytes())
        return rel, {"sha256": file_hash, "pixel_sha256": pixel_hash, "width": width, "height": height}

    with ThreadPoolExecutor(max_workers=4) as pool:
        images = dict(pool.map(inspect, paths))
    print(f"Verified hashes and decoded {len(images)} annotated image files", flush=True)
    return images


def make_groups(records, images):
    parent = {path: path for path in images}

    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    first = {}
    for path, meta in images.items():
        for tag in ("bytes:" + meta["sha256"], "pixels:" + meta["pixel_sha256"]):
            if tag in first:
                union(path, first[tag])
            else:
                first[tag] = path
        name = Path(path).stem.lower()
        if path.startswith(("VQA-RAD/", "VQA-Med-2019/", "VQA-Med-2020/")) and re.fullmatch(r"synpic\d+", name):
            tag = "medpix_image:" + name
            if tag in first:
                union(path, first[tag])
            else:
                first[tag] = path
    image_cases = defaultdict(set)
    for row in records:
        for case_id in row["case_ids"]:
            image_cases[row["image"]].add(case_id)
            tag = "medpix_case:" + case_id
            if tag in first:
                union(row["image"], first[tag])
            else:
                first[tag] = row["image"]
    grouped_paths = defaultdict(list)
    for path in images:
        grouped_paths[find(path)].append(path)
    path_group, groups = {}, {}
    for paths in grouped_paths.values():
        group = "g_" + digest("\n".join(sorted(paths)).encode())[:24]
        groups[group] = {"images": sorted(paths), "records": []}
        for path in paths:
            path_group[path] = group
    for row in records:
        group = path_group[row["image"]]
        row["group_id"] = group
        row["image_sha256"] = images[row["image"]]["sha256"]
        row["pixel_sha256"] = images[row["image"]]["pixel_sha256"]
        groups[group]["records"].append(row)
    ambiguity = [{"image": path, "case_ids": sorted(cases)} for path, cases in sorted(image_cases.items()) if len(cases) > 1]
    return groups, ambiguity


def allocate(groups, seed):
    keys = sorted(groups)
    datasets = sorted({r["dataset"] for g in groups.values() for r in g["records"]})
    features = []
    for key in keys:
        g = groups[key]
        counts = Counter()
        for dataset, image in {(r["dataset"], r["image"]) for r in g["records"]}:
            counts[(dataset, "images")] += 1
        for r in g["records"]:
            ds = r["dataset"]
            counts[(ds, "qa")] += 1
            for field in ("answer_type", "question_type", "organ", "modality", "original_split"):
                counts[(ds, field, r[field])] += 1
        features.append(counts)
    names = sorted(set().union(*(set(c) for c in features)))
    indices = {name: i for i, name in enumerate(names)}
    values = np.zeros((len(keys), len(names)), dtype=np.float64)
    for i, counts in enumerate(features):
        for name, n in counts.items():
            values[i, indices[name]] = n
    totals = values.sum(axis=0)
    targets = RATIOS[:, None] * totals
    weights = np.array([100. if n[1] == "images" else 10. if n[1] == "qa" else 1. for n in names])[None, :] / np.maximum(targets, 1.)
    image_columns = [indices[(ds, "images")] for ds in datasets]
    quotas = np.stack([rounded_counts(int(totals[c])) for c in image_columns], axis=1)
    targets[:, image_columns] = quotas
    current = np.zeros_like(targets)
    assignments = np.full(len(keys), -1, dtype=int)
    rng = np.random.default_rng(seed)
    tie = rng.random(len(keys))
    order = sorted(range(len(keys)), key=lambda i: (
        -int(values[i, image_columns].sum() > 1), -values[i, image_columns].sum(),
        -sum(v for n, v in features[i].items() if n[1] == "qa"), tie[i]))
    for i in order:
        v = values[i]
        feasible = np.all(current[:, image_columns] + v[image_columns] <= quotas, axis=1)
        if not feasible.any():
            raise ValueError("Group cannot fit image quotas; do not split this group to force ratios")
        delta = (weights * (2. * (current - targets) * v + v * v)).sum(axis=1)
        delta[~feasible] = np.inf
        split = int(delta.argmin())
        assignments[i] = split
        current[split] += v
    if not np.array_equal(current[:, image_columns].astype(int), quotas):
        raise ValueError("Image quota mismatch")
    initial_objective = float((weights * (current - targets) ** 2).sum())

    # Equal-size swaps preserve all image quotas and connected groups while
    # improving QA, answer-type, organ, modality and question-type balance.
    buckets = defaultdict(list)
    for i, v in enumerate(values):
        buckets[tuple(v[image_columns].astype(int))].append(i)
    buckets = [np.array(v, dtype=int) for v in buckets.values() if len(v) > 1]
    probabilities = np.array([len(v) for v in buckets], dtype=float)
    probabilities /= probabilities.sum()
    accepted = 0
    for _ in range(120000):
        bucket = buckets[int(rng.choice(len(buckets), p=probabilities))]
        a, b = rng.choice(bucket, size=2, replace=False)
        sa, sb = assignments[a], assignments[b]
        if sa == sb:
            continue
        change = values[b] - values[a]
        delta = (weights[sa] * (2 * (current[sa] - targets[sa]) * change + change ** 2)).sum()
        delta += (weights[sb] * (-2 * (current[sb] - targets[sb]) * change + change ** 2)).sum()
        if delta < -1e-10:
            current[sa] += change
            current[sb] -= change
            assignments[a], assignments[b] = sb, sa
            accepted += 1
    membership = {key: SPLITS[int(assignments[i])] for i, key in enumerate(keys)}
    balance = {ds: {split: {} for split in SPLITS} for ds in datasets}
    for si, split in enumerate(SPLITS):
        for j, name in enumerate(names):
            label = ":".join(name[1:])
            balance[name[0]][split][label] = int(round(current[si, j]))
    return membership, balance, {"initial_objective": initial_objective,
        "final_objective": float((weights * (current - targets) ** 2).sum()), "accepted_swaps": accepted}


def validate(records, membership):
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate record identifiers")
    values = {s: defaultdict(set) for s in SPLITS}
    for r in records:
        split = membership[r["group_id"]]
        for field in ("image", "group_id", "image_sha256", "pixel_sha256"):
            values[split][field].add(r[field])
        values[split]["medpix_case_id"].update(r["case_ids"])
    checks = {}
    for a, b in itertools.combinations(SPLITS, 2):
        checks[f"{a}/{b}"] = {field: len(values[a][field] & values[b][field])
                                for field in ("image", "group_id", "image_sha256", "pixel_sha256", "medpix_case_id")}
    if any(n for pair in checks.values() for n in pair.values()):
        raise ValueError(f"Cross-split leakage: {checks}")
    return checks


def publish(output, records, sources, images, groups, ambiguity, membership, balance, optimization, seed):
    checks = validate(records, membership)
    source_fingerprint = digest(json.dumps(sources, sort_keys=True).encode())
    assignment_fingerprint = digest(json.dumps(membership, sort_keys=True).encode())
    datasets = sorted({r["dataset"] for r in records})
    report = {"protocol": PROTOCOL, "seed": seed, "ratios": dict(zip(SPLITS, RATIOS.tolist())),
        "ratio_unit": "annotated image files; exact largest-remainder quotas per dataset, indivisible image/case groups",
        "image_root": "dataset/VLM; each JSON image path is relative to this directory",
        "datasets": {}, "qa_records_total": len(records), "image_files_total": len(images),
        "connected_groups_total": len(groups), "cross_split_overlap": checks,
        "source_fingerprint": source_fingerprint, "assignment_fingerprint": assignment_fingerprint,
        "source_files": list(sources.values()), "optimization": optimization,
        "original_annotations_overwritten": False, "qa_records_removed": 0,
        "patient_independence_verified": False,
        "limitations": ["Case grouping uses VQA-RAD source case IDs; no complete patient mapping exists for all four datasets.",
            "Exact image files/pixels and shared MedPix IDs are grouped; resized/cropped near-duplicates without shared IDs are not exhaustively identified.",
            "Cross-dataset overlap is assigned to one split, not removed. Leave-one-dataset-out U experiments must also remove held-out groups from visible train/validation."],
        "vqarad_images_with_multiple_case_ids": ambiguity}
    image_rows, cross_groups = [], []
    for gid, group in sorted(groups.items()):
        ds = sorted({r["dataset"] for r in group["records"]})
        if len(ds) > 1:
            cross_groups.append({"group_id": gid, "split": membership[gid], "datasets": ds,
                                 "images": group["images"], "qa_records": len(group["records"])})
        by_image = defaultdict(list)
        for row in group["records"]:
            by_image[row["image"]].append(row)
        for path, rows in sorted(by_image.items()):
            image_rows.append({"dataset": rows[0]["dataset"], "image": path, "split": membership[gid],
                "group_id": gid, "qa_records": len(rows), "sha256": images[path]["sha256"],
                "pixel_sha256": images[path]["pixel_sha256"],
                "original_splits": ";".join(sorted({r["original_split"] for r in rows})),
                "case_ids": ";".join(sorted({c for r in rows for c in r["case_ids"]}))})
    report["cross_dataset_groups"] = len(cross_groups)
    # Source annotations are unchanged; conflicting labels are retained and
    # reported for review instead of guessing a replacement label.
    questions = defaultdict(list)
    for row in records:
        key = (row["dataset"], row["pixel_sha256"], " ".join(row["question"].lower().split()))
        questions[key].append(row)
    conflicts = []
    for (_, _, question), rows in sorted(questions.items()):
        answers = sorted({" ".join(r["answer"].lower().split()) for r in rows})
        if len(answers) > 1:
            conflicts.append({"dataset": rows[0]["dataset"], "group_id": rows[0]["group_id"],
                "split": membership[rows[0]["group_id"]], "question_normalized": question,
                "answers_normalized": answers, "record_ids": [r["id"] for r in rows]})
    report["same_image_question_multiple_answer_groups"] = len(conflicts)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; choose a new --output")
    with tempfile.TemporaryDirectory(prefix=".vlm-split-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        for ds in datasets:
            directory = stage / ds
            directory.mkdir()
            report["datasets"][ds] = {}
            for split in SPLITS:
                selected = sorted((r for r in records if r["dataset"] == ds and membership[r["group_id"]] == split), key=lambda r: r["id"])
                selected = [dict(r, split=split) for r in selected]
                dump(directory / f"{split}.json", selected)
                paths = sorted({r["image"] for r in selected})
                (directory / f"{split}_images.txt").write_text("\n".join(paths) + "\n")
                report["datasets"][ds][split] = {"images": len(paths), "qa_records": len(selected),
                    "groups": len({r["group_id"] for r in selected}),
                    "unique_pixel_hashes": len({r["pixel_sha256"] for r in selected})}
        csv_write(stage / "images.csv", image_rows, list(image_rows[0]))
        dump(stage / "cross_dataset_groups.json", cross_groups)
        dump(stage / "annotation_conflicts.json", conflicts)
        dump(stage / "stratification.json", balance)
        report["output_files"] = [{"path": str(p.relative_to(stage)), "sha256": digest(p.read_bytes()),
                                    "bytes": p.stat().st_size}
                                   for p in sorted(stage.rglob("*")) if p.is_file()]
        dump(stage / "manifest.json", report)
        lines = ["# VLM 固定 7∶1∶2 划分", "", f"协议：`{PROTOCOL}`；seed={seed}。", "",
            "按每套数据的有标注图像文件数设定 70% / 10% / 20% 目标，整数数量采用最大余数法。",
            "同一图像的所有问答、字节/解码后 RGB 像素完全相同的图像、相同 MedPix 图像 ID，",
            "以及 VQA-RAD 标注中连接到同一病例 ID 的图像，合并为不可拆分组。跨数据集也执行上述约束。",
            "在固定图像配额下平衡 QA 数量、开放/封闭答案类型、问题类型及可获得的器官/模态标签。",
            "因此 QA 数量接近但不要求严格等于 7∶1∶2，不通过拆开同图问答凑比例。", "",
            "| 数据集 | 训练图像 / QA | 验证图像 / QA | 测试图像 / QA |", "|---|---:|---:|---:|"]
        for ds in datasets:
            lines.append("| " + ds + " | " + " | ".join(f"{report['datasets'][ds][s]['images']} / {report['datasets'][ds][s]['qa_records']}" for s in SPLITS) + " |")
        lines += ["", "每套数据目录中的 train.json、validation.json、test.json 是新实验入口。",
            "每条记录包含 image/question/answer；image 相对 `dataset/VLM/`，保留全部 source_record 和原始集合信息。",
            "原始图像、原始划分及原始问答均保留，没有移动图像或删除问答。",
            "VQA-RAD 中没有被任何问答引用的额外图像不进入监督划分。", "",
            "验证：所有问答恰好出现一次；任意两集合的图像路径、文件 SHA256、RGB 像素 SHA256、",
            "连接组和已知 MedPix 病例 ID 交集均为零。详细数量与输入/输出哈希见 manifest.json。", "",
            f"跨库关联组 {len(cross_groups)} 个，见 cross_dataset_groups.json；同图同问题存在多个答案的组 {len(conflicts)} 个，",
            "见 annotation_conflicts.json，保留原始答案供复核，不自动猜测或修订。",
            f"VQA-RAD 有 {len(ambiguity)} 张图在来源中关联多个病例 ID，已保守合并关联组，详情见 manifest.json。", "",
            "限制：其余数据没有完整患者映射，不能宣称全部患者独立；未穷举识别裁剪、缩放等近重复图。",
            "同组跨库图像只保证 train/validation/test 不交叉，未删除跨库重叠。做留一数据集 U 实验时，",
            "仍需按 group_id 排除源端训练/验证中与目标数据集重合的组；不能直接把这些库视为完全独立。", "",
            "本次只生成数据划分，不切换项目训练加载器，也不改已有实验结果或队列。", "",
            "复现：", "```bash",
            "```", "", f"划分指纹：`{assignment_fingerprint}`。", ""]
        (stage / "README.md").write_text("\n".join(lines), encoding="utf-8")
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True, help="Intermediate output; normally called by prepare_vlm_data.py in a temporary directory")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    records, sources = load_records()
    print("Loaded QA records:", dict(Counter(r["dataset"] for r in records)), flush=True)
    images = image_audit(records, sources)
    groups, ambiguity = make_groups(records, images)
    print(f"Created {len(groups)} indivisible groups; allocating splits", flush=True)
    membership, balance, optimization = allocate(groups, args.seed)
    report = publish(args.output, records, sources, images, groups, ambiguity, membership, balance, optimization, args.seed)
    print(json.dumps({"output": str(args.output), "datasets": report["datasets"],
        "cross_split_overlap": report["cross_split_overlap"],
        "cross_dataset_groups": report["cross_dataset_groups"],
        "annotation_conflicts": report["same_image_question_multiple_answer_groups"],
        "assignment_fingerprint": report["assignment_fingerprint"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
