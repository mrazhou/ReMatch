import torch
from diffusers import FluxPipeline

import rematch


def main():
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


if __name__ == "__main__":
    main()
