<h2 align="center">Relaxed Bipartite Matching with Structural Inertia for Efficient Diffusion</h2>
<p align="center"><b>KDD 2026</b> | <a href="https://dl.acm.org/doi/10.1145/3770855.3817743">[Paper]</a> | <a href="https://github.com/mrazhou/ReMatch">[Code]</a> </p>

ReMatch is a **training-free** acceleration framework for diffusion inference. It improves single-pass bipartite token merging with cascaded random partitions and reuses merge topology across nearby layers.

![Fidelity-efficiency trade-off](assets/structural_inertia_similarity.png)
![Fidelity-efficiency trade-off](assets/high_resolution_ballerina.png)

## Method

- **Relaxed Bipartite Matching:** cascade `M` independent random bipartite partitions. Expected candidate recall is `R_M = 1 - 2^-M`; default `M=2` gives `0.75`.
- **Structural Inertia:** compute full merge topology at keyframe layers and reuse the cached topology for nearby layers. Default interval: `cache_time=4`.
- **FLUX single-stream handling:** merge only image tokens; keep text tokens unchanged; merge rotary embeddings consistently with image-token topology.

## Results

FLUX.1-dev, 1024×1024, `ratio=0.40`. Lower FID is better; higher CLIP is better.

| Method | Time (s) ↓ | Speed ↑ | COCO FID ↓ | COCO CLIP ↑ | ImageNet FID ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLUX.1-dev | 18.36 | - | 32.31 | 30.94 | 38.14 |
| ToMeSD | 15.12 | 1.214x | 30.11 | 31.14 | 37.04 |
| SiTo | 15.38 | 1.194x | 29.23 | 31.15 | 36.56 |
| **ReMatch** | **15.08** | **1.218x** | **28.77** | **31.16** | **36.50** |

ReMatch also works with Stable Diffusion v1.5, high-resolution DrawBench, and sparse attention. Full experiment tables and ablations are reported in the paper.

## Installation

```bash
conda create -n rematch python=3.9
conda activate rematch
pip install -r requirements.txt
pip install -e .
```

Or:

```bash
conda env create -f environment.yml
conda activate rematch
pip install -e .
```

For PyTorch, install the build matching your GPU driver and CUDA runtime. Full environment snapshots: `environment-full.yml`, `requirements-full.txt`.

## Quick Start

```python
import torch
from diffusers import FluxPipeline
import rematch

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    torch_dtype=torch.bfloat16,
).to("cuda")

rematch.apply_patch(
    pipe,
    ratio=0.4,
    merge_time=2,
    cache_time=4,
)

image = pipe(
    "A high-quality photo of a corgi wearing sunglasses on a beach.",
    num_inference_steps=20,
    guidance_scale=3.5,
).images[0]
image.save("rematch_flux_example.png")

rematch.remove_patch(pipe)
```

Run the included example:

```bash
python examples/flux_minimal.py
```

## API

```python
rematch.apply_patch(
    model,
    ratio=0.4,
    max_downsample=1,
    use_rand=True,
    merge_attn=True,
    merge_mlp=False,
    rlist_attn=None,
    rlist_mlp=None,
    use_cache=True,
    cache_time=4,
    merge_time=2,
)
```

Key arguments:

- `ratio`: target token reduction ratio.
- `merge_time`: number of cascaded relaxed bipartite matching passes. Default: `2`.
- `cache_time`: structural inertia interval. Default: `4`.
- `use_rand`: random token partitioning for bipartite matching.
- `merge_attn`: apply merging around attention blocks.
- `merge_mlp`: apply merging around MLP blocks. Default: disabled.
- `rlist_attn`: optional per-layer ratio list.

Remove the patch:

```python
rematch.remove_patch(pipe)
```

## FLUX Benchmark

Main entry: `scripts/benchmark_flux.py`. Default config matches the main paper setting.

```bash
bash scripts/run_flux_main.sh
```

Short smoke test:

```bash
NUM_SAMPLES=20 bash scripts/run_flux_main.sh
```

With FID reference:

```bash
bash scripts/run_flux_main.sh --fid-reference /path/to/coco/val2017
```

Outputs:

```text
outputs/flux_main_rematch/
  images/
  metrics.json
```

The script expects COCO captions at `./coco/annotations/captions_val2017.json` unless `CAPTION_JSON` or `--caption-json` is provided. By default it uses local model files; add `--allow-download` to allow Diffusers downloads.

## Code Map

- `rematch/merge.py`: relaxed random bipartite matching and cluster-map construction.
- `rematch/patch.py`: Diffusers patching, merge/unmerge, structural cache, FLUX single-stream handling.
- `examples/flux_minimal.py`: minimal FLUX example.
- `scripts/benchmark_flux.py`: FLUX.1-dev latency, image saving, optional FID.
- `scripts/run_flux_main.sh`: wrapper for the main FLUX ReMatch configuration.

## Supported Blocks

This release patches Diffusers pipelines exposing either:

- `unet` with `BasicTransformerBlock`, or
- `transformer` with `FluxSingleTransformerBlock`.

For FLUX single-stream blocks, ReMatch merges only image tokens and keeps text tokens unchanged.

## Citation

```bibtex
@inproceedings{zhou2026rematch,
  title     = {Relaxed Bipartite Matching with Structural Inertia for Efficient Diffusion},
  author    = {Zhou, Qing and Gong, Xiyao and Wu, Weiming and Jia, Yuyu and Gao, Junyu and Wang, Qi},
  booktitle = {Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2026},
  doi       = {10.1145/3770855.3817743}
}
```
