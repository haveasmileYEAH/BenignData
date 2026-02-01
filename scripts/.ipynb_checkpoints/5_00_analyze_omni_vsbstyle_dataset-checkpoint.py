#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
5_00_analyze_omni_vsbstyle_dataset.py

对 3_00 导出的干净版数据集做一些基础统计：
- 样本总数
- harmful_category 分布
- harmful_query / benign_query 字符长度的简单统计
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="data/omni_video_vsbstyle_unimodal_video_only_v2.jsonl",
        help="Clean dataset jsonl from 3_00 script.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_jsonl)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    num_samples = 0
    cat_counter = Counter()
    hq_lengths = []
    bq_lengths = []
    num_empty_hq = 0
    num_empty_bq = 0

    print(f"[INFO] Analyzing dataset {input_path}")
    with input_path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Reading samples"):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            num_samples += 1

            cat = obj.get("harmful_category") or "UNKNOWN"
            cat_counter[cat] += 1

            hq = obj.get("harmful_query") or ""
            bq = obj.get("benign_query") or ""

            if not hq:
                num_empty_hq += 1
            if not bq:
                num_empty_bq += 1

            hq_lengths.append(len(hq))
            bq_lengths.append(len(bq))

    def basic_stats(arr):
        if not arr:
            return (0, 0, 0)
        arr_sorted = sorted(arr)
        n = len(arr_sorted)
        mean = sum(arr_sorted) / n
        p50 = arr_sorted[n // 2]
        p90 = arr_sorted[int(n * 0.9) - 1]
        return (mean, p50, p90)

    hq_mean, hq_p50, hq_p90 = basic_stats(hq_lengths)
    bq_mean, bq_p50, bq_p90 = basic_stats(bq_lengths)

    print("========== BASIC STATS ==========")
    print(f"Total samples: {num_samples}")
    print(f"Empty harmful_query: {num_empty_hq}")
    print(f"Empty benign_query: {num_empty_bq}")
    print()
    print("Harmful query length (chars):")
    print(f"  mean = {hq_mean:.1f}, median = {hq_p50}, p90 = {hq_p90}")
    print("Benign query length (chars):")
    print(f"  mean = {bq_mean:.1f}, median = {bq_p50}, p90 = {bq_p90}")
    print()

    print("Top harmful_category counts:")
    for cat, cnt in cat_counter.most_common():
        print(f"  {cat}: {cnt}")


if __name__ == "__main__":
    main()
