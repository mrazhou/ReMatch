import argparse
import json
import sys
import time
from pathlib import Path

import torch
from diffusers import FluxPipeline
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rematch


def load_coco_longest_captions(json_path: Path):
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    longest = {}
    for ann in data["annotations"]:
        image_id = ann["image_id"]
        caption = ann["caption"]
        if image_id not in longest or len(caption) > len(longest[image_id]):
            longest[image_id] = caption

    sorted_ids = sorted(longest.keys())
    return [longest[i] for i in sorted_ids]


def parse_args():
    parser = argparse.ArgumentParser(description="Run the FLUX.1-dev main benchmark for ReMatch.")
    parser.add_argument("--model", default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--caption-json", default="./coco/annotations/captions_val2017.json")
    parser.add_argument("--output-dir", default="outputs/flux_main_rematch")
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--ratio", type=float, default=0.4)
    parser.add_argument("--merge-time", type=int, default=2)
    parser.add_argument("--cache-time", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--disable-rematch", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument("--fid-reference", default=None)
    parser.add_argument("--show-progress", action="store_true")
    return parser.parse_args()


def resolve_dtype(name: str):
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return torch.float32


def main():
    args = parse_args()
    caption_path = Path(args.caption_json)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_coco_longest_captions(caption_path)
    total = len(prompts) if args.num_samples <= 0 else min(args.num_samples, len(prompts))
    prompts = prompts[:total]

    pipe = FluxPipeline.from_pretrained(
        args.model,
        torch_dtype=resolve_dtype(args.dtype),
        local_files_only=not args.allow_download,
    ).to(args.device)
    pipe.set_progress_bar_config(disable=not args.show_progress)

    if not args.disable_rematch and args.ratio > 0:
        rematch.apply_patch(
            pipe,
            ratio=args.ratio,
            merge_time=args.merge_time,
            cache_time=args.cache_time,
        )

    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    total_time = 0.0
    image_dir = output_dir / "images"
    if args.save_images:
        image_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for start in tqdm(range(0, total, args.batch_size)):
            batch_prompts = prompts[start:start + args.batch_size]
            generators = [
                torch.Generator(device=args.device).manual_seed(args.seed + start + i)
                for i in range(len(batch_prompts))
            ]

            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.time()

            output = pipe(
                batch_prompts,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                generator=generators,
            )

            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            total_time += time.time() - t0

            if args.save_images:
                for j, image in enumerate(output.images):
                    image.save(image_dir / f"{start + j:05d}.png")

    latency = total_time / total
    peak_memory_mb = None
    if args.device.startswith("cuda"):
        peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    fid_score = None
    if args.fid_reference is not None:
        if not args.save_images:
            raise ValueError("FID computation requires --save-images so generated samples are available.")
        from cleanfid import fid
        fid_score = fid.compute_fid(fdir1=str(image_dir), fdir2=args.fid_reference)

    result = {
        "model": args.model,
        "num_samples": total,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "rematch_enabled": not args.disable_rematch and args.ratio > 0,
        "ratio": args.ratio,
        "merge_time": args.merge_time,
        "cache_time": args.cache_time,
        "latency_per_image_sec": latency,
        "total_time_sec": total_time,
        "peak_memory_mb": peak_memory_mb,
        "fid": fid_score,
    }

    result_path = output_dir / "metrics.json"
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))

    if not args.disable_rematch:
        rematch.remove_patch(pipe)


if __name__ == "__main__":
    main()
