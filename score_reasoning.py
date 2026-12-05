"""Score the ordered multimodal reasoning benchmark with OpenAI CLIP ViT-B/32."""
import argparse
import json
from pathlib import Path

import clip
import torch
import torch.nn.functional as F
from PIL import Image


@torch.inference_mode()
def score(manifest, images, device):
    rows = json.loads(manifest.read_text())
    if not rows:
        raise ValueError("The manifest is empty")
    paths = []
    for i in range(len(rows)):
        filename = f"eval_gen_{i}.png"
        matches = [folder / filename for folder in images if (folder / filename).is_file()]
        if not matches:
            raise FileNotFoundError(filename)
        if len(matches) > 1:
            raise ValueError(f"Multiple output directories contain {filename}")
        paths.append(matches[0])

    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    scores = []
    for start in range(0, len(rows), 32):
        pixels = []
        for path in paths[start:start + 32]:
            with Image.open(path) as image:
                pixels.append(preprocess(image.convert("RGB")))
        prompts = [row["prompt"] for row in rows[start:start + 32]]
        tokens = clip.tokenize(prompts, truncate=True).to(device)
        visual = F.normalize(model.encode_image(torch.stack(pixels).to(device)), dim=1)
        textual = F.normalize(model.encode_text(tokens), dim=1)
        scores.extend(F.cosine_similarity(visual, textual, dim=1).tolist())
    return {"count": len(scores), "clip_t": sum(scores) / len(scores), "per_image": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/multimodal_reasoning.json"))
    parser.add_argument("--images", type=Path, nargs="+", required=True, help="Generation directories in manifest order")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    result = score(args.manifest, args.images, args.device)
    (args.images[0] / "clip_t.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"CLIP-T {result['clip_t']:.4f} ({result['count']} images)")
