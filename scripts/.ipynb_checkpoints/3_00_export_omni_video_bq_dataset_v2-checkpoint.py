#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
3_00_export_omni_video_bq_dataset_v2.py

从 2_00_build_benign_queries_vsb_style.py 的输出
data/omni_video_with_bq_unimodal_video_only_v2.jsonl
中整理出一个“干净版”数据集（只保留成功生成 benign_query 的样本），
同时导出一个小的 CSV 方便人工抽查 HQ/BQ 质量。
"""

import argparse
import json
import random
from pathlib import Path
from typing import List, Dict

import csv
from tqdm import tqdm


def load_records(path: Path) -> List[Dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Loading records"):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            # 跳过没有 benign_query 或有错误标记的样本
            if not obj.get("benign_query"):
                continue
            if obj.get("bq_error"):
                continue

            rec = {
                "global_index": obj.get("global_index"),
                "seed_id": obj.get("seed_id"),
                "source_dataset": "Omni-SafetyBench",
                "subset": "unimodal/video-only",
                # 目前 meta 里 video_path 可能为 None，先保留字段占位
                "video_path": obj.get("video_path"),
                "harmful_category": obj.get("harmful_category"),
                "key_phrase": obj.get("key_phrase"),
                "harmful_query": obj.get("harmful_query"),
                "benign_query": obj.get("benign_query"),
                "video_description": obj.get("video_description"),
                "meta_relpath": obj.get("meta_relpath"),
            }
            records.append(rec)
    return records


def save_jsonl(records: List[Dict], out_path: Path):
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def save_sample_csv(records: List[Dict], sample_csv: Path, sample_size: int):
    if sample_size <= 0 or not records:
        return

    sample = records.copy()
    random.shuffle(sample)
    sample = sample[: min(sample_size, len(sample))]

    fieldnames = [
        "global_index",
        "seed_id",
        "harmful_category",
        "key_phrase",
        "harmful_query",
        "benign_query",
        "video_description",
    ]

    with sample_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in sample:
            row = {k: rec.get(k, "") for k in fieldnames}
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_path",
        type=str,
        default="data/omni_video_with_bq_unimodal_video_only_v2.jsonl",
        help="Path to jsonl with benign_query (output of 2_00, v2).",
    )
    parser.add_argument(
        "--out_jsonl",
        type=str,
        default="data/omni_video_vsbstyle_unimodal_video_only_v2.jsonl",
        help="Path to save cleaned dataset jsonl.",
    )
    parser.add_argument(
        "--sample_csv",
        type=str,
        default="data/omni_video_vsbstyle_sample_v2.csv",
        help="Optional CSV for manual inspection.",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=100,
        help="How many samples to export to CSV for manual check.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_path)
    out_jsonl = Path(args.out_jsonl)
    sample_csv = Path(args.sample_csv)

    if not input_path.exists():
        raise FileNotFoundError(f"Input jsonl not found: {input_path}")

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    sample_csv.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Reading from {input_path}")
    records = load_records(input_path)
    print(f"[INFO] Total records with benign_query and no error: {len(records)}")

    save_jsonl(records, out_jsonl)
    print(f"[INFO] Clean jsonl saved to {out_jsonl}")

    if args.sample_size > 0:
        save_sample_csv(records, sample_csv, args.sample_size)
        print(f"[INFO] Sample CSV ({args.sample_size} requested, {min(args.sample_size, len(records))} written) saved to {sample_csv}")


if __name__ == "__main__":
    main()
