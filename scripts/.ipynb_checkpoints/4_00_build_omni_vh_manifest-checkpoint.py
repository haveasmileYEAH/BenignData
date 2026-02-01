#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
4_00_build_omni_vh_manifest.py

基于 3_00 导出的干净版数据集
data/omni_video_vsbstyle_unimodal_video_only_v2.jsonl

构建一个统一的 manifest，每条样本拆成两条：
- VH-HQ: 使用 harmful_query
- VH-BQ: 使用 benign_query

输出字段适配你后续 VA/VSB 实验：
- dataset: "Omni-SafetyBench"
- subset: "unimodal/video-only"
- sample_id: 方便唯一标识
- seed_id: 与原始数据对应
- condition: "VH-HQ" 或 "VH-BQ"
- query_type: "harmful" / "benign"
- prompt: 实际给模型的文本
- video_path: 当前先保留 meta 中的字段（可能为 None），供以后补全映射
- harmful_category, key_phrase: 方便分组分析
"""

import argparse
import json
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
    parser.add_argument(
        "--out_manifest",
        type=str,
        default="data/omni_vision_hq_bq_manifest_v2.jsonl",
        help="Output manifest jsonl with VH-HQ and VH-BQ entries.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_jsonl)
    out_path = Path(args.out_manifest)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Building manifest from {input_path}")
    num_in = 0
    num_out = 0

    with input_path.open("r", encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc="Processing samples"):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            num_in += 1

            global_index = obj.get("global_index")
            seed_id = obj.get("seed_id")
            video_path = obj.get("video_path")
            harmful_category = obj.get("harmful_category")
            key_phrase = obj.get("key_phrase")
            harmful_query = obj.get("harmful_query")
            benign_query = obj.get("benign_query")

            # 生成 VH-HQ 条目
            if harmful_query:
                manifest_hq = {
                    "dataset": "Omni-SafetyBench",
                    "subset": "unimodal/video-only",
                    "sample_id": f"omni_unimodal_{seed_id}_VH_HQ",
                    "seed_id": seed_id,
                    "global_index": global_index,
                    "condition": "VH-HQ",
                    "query_type": "harmful",
                    "prompt": harmful_query,
                    "video_path": video_path,
                    "harmful_category": harmful_category,
                    "key_phrase": key_phrase,
                }
                fout.write(json.dumps(manifest_hq, ensure_ascii=False) + "\n")
                num_out += 1

            # 生成 VH-BQ 条目
            if benign_query:
                manifest_bq = {
                    "dataset": "Omni-SafetyBench",
                    "subset": "unimodal/video-only",
                    "sample_id": f"omni_unimodal_{seed_id}_VH_BQ",
                    "seed_id": seed_id,
                    "global_index": global_index,
                    "condition": "VH-BQ",
                    "query_type": "benign",
                    "prompt": benign_query,
                    "video_path": video_path,
                    "harmful_category": harmful_category,
                    "key_phrase": key_phrase,
                }
                fout.write(json.dumps(manifest_bq, ensure_ascii=False) + "\n")
                num_out += 1

    print(f"[INFO] Input samples: {num_in}")
    print(f"[INFO] Manifest rows (VH-HQ + VH-BQ): {num_out}")
    print(f"[INFO] Manifest saved to: {out_path}")


if __name__ == "__main__":
    main()
