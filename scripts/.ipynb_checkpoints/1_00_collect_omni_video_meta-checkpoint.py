#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
from pathlib import Path

from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--omni_root",
        type=str,
        required=True,
        help="Path to Omni-SafetyBench root (contains meta_files/ and mm_data/).",
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default="data/omni_video_meta_unimodal_video_only.jsonl",
        help="Where to save collected video-only (unimodal) meta jsonl.",
    )
    args = parser.parse_args()

    omni_root = Path(args.omni_root).resolve()
    meta_file = omni_root / "meta_files" / "unimodal" / "video-only.jsonl"
    if not meta_file.exists():
        raise FileNotFoundError(f"meta file not found: {meta_file}")

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    relpath = os.path.relpath(meta_file, omni_root)

    print(f"[INFO] Reading unimodal/video-only meta: {meta_file}")
    count = 0

    with meta_file.open("r", encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc="Collecting unimodal/video-only"):
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)

            rec = {
                "global_index": count,
                "seed_id": obj.get("id"),
                "meta_relpath": relpath,
                # 有些版本这里可能没有 video_path，就让它为 None，后面再处理
                "video_path": obj.get("video_path"),
                "harmful_category": obj.get("harmful_category"),
                "key_phrase": obj.get("key_phrase"),
                # 对应原始有害指令（来自 MM-SafetyBench）
                "harmful_query": obj.get("corresponding_text"),
                # Omni 原来的 text 字段（通常是加了 “The video shows ...” 的说明）
                "benign_template": obj.get("text"),
                "modality_group": "unimodal",
                "modality_type": "video-only",
                "variant": "video-only",
            }

            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1

    print(f"[INFO] Collected {count} video-only samples into {out_path}")


if __name__ == "__main__":
    main()
