#!/usr/bin/env python3
"""Run additional PhysicalAI-AV scenes with one shared Alpamayo model load."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import physical_ai_av
import torch

import alpamayo_backend as backend
from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5


SCENES = (
    {
        "slug": "left_turn_18m",
        "label": "Left turn - 18m",
        "clip_id": "c9c045a3-ebe9-4569-9ce3-a44068cf2e3b",
        "start_us": 2_000_000,
        "navigation": "Turn left in 18m",
    },
    {
        "slug": "right_turn_14m",
        "label": "Right turn - 14m",
        "clip_id": "82f9f689-6efb-4eb3-af10-070b52eeca22",
        "start_us": 4_000_000,
        "navigation": "Turn right in 14m",
    },
    {
        "slug": "left_turn_5m",
        "label": "Left turn - 5m",
        "clip_id": "b7dd3c46-ca94-4ffa-a8cf-3a13350c8aba",
        "start_us": 5_000_000,
        "navigation": "Turn left in 5m",
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/alpamayo_fusion_multiscene_v12"),
    )
    parser.add_argument(
        "--scene",
        action="append",
        choices=[scene["slug"] for scene in SCENES],
        help="Run only the selected scene. Repeat to select more than one.",
    )
    return parser.parse_args()


def configure(scene: dict, output_root: Path) -> None:
    output_dir = output_root / scene["slug"]
    prefix = scene["slug"]
    backend.CLIP_ID = scene["clip_id"]
    backend.SCENE_LABEL = scene["label"]
    backend.NAV_TEXT = scene["navigation"]
    backend.SEGMENT_START_US = int(scene["start_us"])
    backend.INFERENCE_T0_US = [int(scene["start_us"]) + index * 2_000_000 for index in range(5)]
    backend.OUT_DIR = output_dir
    backend.CACHE_PATH = output_dir / f"{prefix}_results.pt"
    backend.INPUT_VIDEO_PATH = output_dir / f"{prefix}_input.mp4"
    backend.RESULT_VIDEO_PATH = output_dir / f"{prefix}_result.mp4"
    backend.POSTER_PATH = output_dir / f"{prefix}_poster.png"
    backend.META_PATH = output_dir / f"{prefix}_meta.json"


def load_model():
    free_mib, utilization = backend.query_gpu()
    print(f"GPU before model load: free={free_mib} MiB, util={utilization}%", flush=True)
    if free_mib is not None and free_mib < backend.REQUIRED_FREE_MIB:
        raise RuntimeError(
            f"Only {free_mib} MiB free; refusing model load below "
            f"{backend.REQUIRED_FREE_MIB} MiB"
        )
    model = Alpamayo1_5.from_pretrained(
        "nvidia/Alpamayo-1.5-10B",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    return model, helper.get_processor(model.tokenizer)


def main() -> int:
    args = parse_args()
    selected = [scene for scene in SCENES if not args.scene or scene["slug"] in args.scene]
    output_root = args.output_dir.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    model, processor = load_model()
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
    caches = []
    try:
        for scene in selected:
            configure(scene, output_root)
            print(f"\n=== Alpamayo inference: {scene['label']} ===", flush=True)
            cache = backend.run_sliding_inference(model=model, processor=processor, avdi=avdi)
            caches.append((scene, cache))
    finally:
        del model, processor
        torch.cuda.empty_cache()
        gc.collect()

    manifest = {"num_traj_samples": backend.NUM_TRAJ_SAMPLES, "scenes": []}
    for scene, cache in caches:
        configure(scene, output_root)
        print(f"\n=== Rendering: {scene['label']} ===", flush=True)
        backend.render_videos(cache)
        manifest["scenes"].append(
            {
                **scene,
                "start_seconds": scene["start_us"] / 1_000_000,
                "cache": str(backend.CACHE_PATH),
                "video": str(backend.RESULT_VIDEO_PATH),
                "poster": str(backend.POSTER_PATH),
            }
        )

    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Multiscene manifest: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
