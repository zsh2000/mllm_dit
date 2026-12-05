"""Generate subject-conditioned images using the InternVL3-8B double-LAP adapter."""
import argparse
import json
from pathlib import Path


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to dit_lora.safetensors")
    parser.add_argument("--manifest", type=Path, default=Path("datasets/dreambench_singleip.json"))
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--internvl", default="OpenGVLab/InternVL3-8B-hf")
    parser.add_argument("--mllm-only", action="store_true",
                        help="Use the stage-1 adapter with InternVL as the only reference-image encoder")
    parser.add_argument("--seed", type=int, default=42, help="Base noise seed (default 42), incremented by manifest index")
    parser.add_argument("--start-index", type=int, default=0, help="First zero-based manifest index")
    parser.add_argument("--limit", type=int, help="Number of entries to generate, starting at --start-index")
    return parser.parse_args()


def configure_adapter(model, config, device):
    from uno.flux.util import set_lora, set_mlp_lora

    model.requires_grad_(False)
    model.add_dual_layerwise_attention_pooling(
        config.num_hidden_layers + 1, config.hidden_size, depth=1, num_heads=32,
        ffn_dim_multiplier=1.3,
    )
    model.add_internvl_module(config.hidden_size)
    # The benchmark initialized LoRA on CUDA before loading the checkpoint.
    # This advances the RNG used by the reference VAE and conditioning dropout.
    set_lora(model, 512, device=device)
    set_mlp_lora(model, lora_rank=512, network_alpha=None, target_modules=["vector_in"], device=device)


def load_adapter(model, checkpoint):
    from safetensors.torch import load_file
    weights = load_file(str(checkpoint))
    required = {name for name, _ in model.named_parameters()
                if ".processor." in name or ".lora_" in name or
                name.startswith(("text_layerwise_attention_pooling.", "image_layerwise_attention_pooling.", "internvl_projector."))}
    missing = required - weights.keys()
    extra = weights.keys() - required
    if missing or extra:
        raise ValueError(f"Unexpected adapter layout. Missing keys: {sorted(missing)}; extra keys: {sorted(extra)}")
    model.load_state_dict(weights, strict=False)


def main():
    args = arguments()
    import torch
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from sampling import get_models, inference
    from uno.dataset.uno_padding_for_mllm import FluxMultiRefDatasetV2

    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    dataset = FluxMultiRefDatasetV2(str(args.manifest), resolution=512)
    start = args.start_index
    stop = len(dataset) if args.limit is None else start + args.limit
    if not 0 <= start < stop <= len(dataset):
        raise ValueError("The requested range must contain at least one entry and fit within the manifest")
    refs = []
    for item in dataset.data_dicts[start:stop]:
        images = item["image_paths"]
        if not images:
            raise ValueError("Each prompt requires at least one reference")
        paths = [(args.manifest.parent / image).resolve() for image in images]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        refs.append(paths)

    accelerator = Accelerator(mixed_precision="bf16")
    if accelerator.device.type != "cuda" or accelerator.num_processes != 1:
        raise RuntimeError("Run generate.py directly with one CUDA GPU")
    args.output.mkdir(parents=True, exist_ok=False)
    set_seed(42)
    dit, vae, internvl, clip, processor = get_models("flux-dev", "cpu", internvl_model_path=args.internvl)
    device = accelerator.device
    configure_adapter(dit, internvl.config.text_config, device)
    load_adapter(dit, args.checkpoint)
    dit.to(device, torch.bfloat16).eval()
    # The original DreamBench generator kept dropout active in these modules.
    dit.text_layerwise_attention_pooling.train()
    dit.image_layerwise_attention_pooling.train()
    dit.internvl_projector.train()
    vae.to(device, torch.float32).eval()
    internvl.to(device, torch.bfloat16).eval()
    clip.to(device, torch.bfloat16).eval()
    results = []
    with torch.inference_mode():
        for i, paths in enumerate(refs, start=start):
            batch = dataset.collate_fn([dataset[i]])
            image = inference(batch, dit, internvl, clip, vae, processor, accelerator,
                              seed=args.seed + i, eval_mode="text+image", enable_timestep_awareness=not args.mllm_only,
                              mllm_only=args.mllm_only,
                              early_cfg_scale=2.5, middle_cfg_scale=2.5, late_cfg_scale=2.5,
                              early_threshold=0.95, late_threshold=0.85)
            path = args.output / f"eval_gen_{i}.png"
            image.save(path)
            results.append(dict(index=i, prompt=batch["txt"][0], image_path=str(paths[0]),
                                reference_paths=[str(p) for p in paths], output_path=str(path.resolve()),
                                success=True, seed=args.seed+i))
    (args.output / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
