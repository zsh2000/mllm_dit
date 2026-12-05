# Squeezing Capacity from Multimodal Large Language Models for Subject-driven Generation

[![arXiv](https://img.shields.io/badge/arXiv-2605.26111-b31b1b)](https://arxiv.org/abs/2605.26111)
[![Project Page](https://img.shields.io/badge/Project_Page-green)](https://zsh2000.github.io/squeeze-mllm-subject-gen/)
[![Checkpoint](https://img.shields.io/badge/GitHub_Release-Checkpoint-blue)](https://github.com/zsh2000/squeeze-mllm-subject-gen/releases/tag/checkpoint-v1.0)

**[Shuhong Zheng](https://zsh2000.github.io/)<sup>1</sup>, [Aashish Kumar Misraa](https://misraa.fyi/about/)<sup>2</sup>, [Yu-Teng Li](https://thekevinli.github.io/)<sup>2</sup>, [Yu-Jhe Li](https://yujheli.github.io/)<sup>3†</sup>, [Igor Gilitschenski](https://www.gilitschenski.org/igor/)<sup>1†</sup>**

<sup>1</sup>University of Toronto & Vector Institute, <sup>2</sup>Adobe Inc., <sup>3</sup>Google<br>
†Joint advising

## Overview

Our model performs feed-forward subject-driven generation, which takes an image describing the identity of a subject and a text prompt as input, and output a generated image that contains the identity of the reference subject and conforms the text prompt. Specifically, we utilize multimodal large language model (MLLM) to encode the text prompt and reference images jointly, and our Dual Layer Aggregation module pools image and text tokens separately across the hidden layers. The obtained text and image features are used to guide the generation process. 

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="Model architecture showing the InternVL and VAE conditioning paths, with a detail of layerwise attention pooling." />
</p>

## Environment Setup

We tested the code on one H100 with Python 3.11, PyTorch 2.7.1, Transformers 4.57.1, and FlashAttention 2.8.3. To run it locally, use a CUDA GPU with BF16 support.

```bash
git clone https://github.com/zsh2000/mllm_dit.git
cd mllm_dit
```

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "setuptools<81" wheel packaging ninja
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

Accept the access terms for FLUX.1-dev on Hugging Face, then run `hf auth login`. These are the model versions we used. [FLUX.1-dev and its autoencoder](https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/45d95c497444bbaebe766e1528792fc9158c0c3a) · [InternVL3-8B](https://huggingface.co/OpenGVLab/InternVL3-8B-hf/tree/259a3b64a14623c0ec91a045cb43f7c5af5fa6af) · [CLIP ViT-L/14 text encoder](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

---

## Checkpoint Preparation

For subject-driven generation, download the InternVL3-8B double-LAP adapter and unpack it with `zstd`. Allow about 4 GiB for the archive (1.68 GiB) and the extracted weights (2.17 GiB). For MLLM-only inference, use the [stage-1 checkpoint](#stage-1-checkpoint).

```bash
mkdir -p weights
curl --fail --location --retry 3 \
  https://github.com/zsh2000/squeeze-mllm-subject-gen/releases/download/checkpoint-v1.0/dit_lora.safetensors.zst \
  -o weights/dit_lora.safetensors.zst
zstd -d weights/dit_lora.safetensors.zst -o weights/dit_lora.safetensors
echo 'd4c8d6fccc092fe599523875ce22b8d321c42daff44d452c7ab0eb0135b1bd85  weights/dit_lora.safetensors' | sha256sum -c -
```

If you already have the base models on disk, point `FLUX_DEV` and `AE` to the FLUX and autoencoder files. Set `CLIP` to the CLIP text encoder directory and pass the InternVL directory with `--internvl`.

---

## Data Preparation

For DreamBench and our multimodal reasoning benchmark, download the DreamBooth reference photos into `datasets/dreambooth`. We include the [750 DreamBench prompts](datasets/dreambench_singleip.json) in the repository. If you’re using your own photos, refer to [Inference](#inference).

```bash
git clone https://github.com/google/dreambooth.git datasets/dreambooth
git -C datasets/dreambooth checkout 4f887af7970a06fc0cd3adaa1d0b368547d6a1d0
```

```text
datasets/
├── dreambench_singleip.json
└── dreambooth/
    └── dataset/
        ├── backpack/02.jpg
        ├── …
        └── wolf_plushie/04.jpg
```

---

## Inference

To try the model on your own photo, place it next to `example.json`. Here we use a backpack photo and ask the model to put it in the jungle.

```json
[{"prompt": "a backpack in the jungle", "image_paths": ["backpack.jpg"]}]
```

```bash
python generate.py --checkpoint weights/dit_lora.safetensors \
  --manifest example.json --output outputs/example
```

---

## Multimodal reasoning benchmark

Can the model tell which part of a photo the prompt refers to? In our first example, the photo shows a cat wearing a hat. We ask for “a dog wearing a hat.” The model needs to keep the hat and change the animal. In the two-photo examples, the second photo shows the subject we want to generate. [Benchmark construction in Appendix G](https://arxiv.org/html/2605.26111v1#A7)

Of the 350 prompts, 170 use one photo and 180 use two. We include all 50 USO-generated images. The other nine photos come from the DreamBooth download above. [Prompts and image paths](datasets/multimodal_reasoning.json) · [USO reference images](datasets/reasoning/uso)

### Stage-1 checkpoint

For this benchmark we use the stage-1 adapter. InternVL3-8B reads the prompt and reference photos, and FLUX uses the pooled features along with its CLIP text vector. The VAE decodes the final image. [Download the stage-1 weights](https://github.com/zsh2000/squeeze-mllm-subject-gen/releases/tag/stage1-v1.0)

```bash
mkdir -p weights
curl --fail --location --retry 3 \
  https://github.com/zsh2000/squeeze-mllm-subject-gen/releases/download/stage1-v1.0/stage1.safetensors.zst \
  -o weights/stage1.safetensors.zst
zstd -d weights/stage1.safetensors.zst -o weights/stage1.safetensors
echo '4940ca0c7850851330d75e29a1edf1b37552faa99d990b1f09113534c585d7a2  weights/stage1.safetensors' | sha256sum -c -
```

### MLLM-only inference and CLIP-T

To try MLLM-only inference on your backpack photo, use the same `example.json` as above.

```bash
python generate.py --mllm-only --checkpoint weights/stage1.safetensors \
  --manifest example.json --output outputs/example-stage1
```

We ran the first 340 examples together, then started a fresh process for the last 10. The commands below follow that split and generate one 512 × 512 image per prompt using 25 denoising steps and guidance 4.

```bash
python generate.py --mllm-only --checkpoint weights/stage1.safetensors \
  --manifest datasets/multimodal_reasoning.json --limit 340 --output outputs/reasoning
python generate.py --mllm-only --checkpoint weights/stage1.safetensors \
  --manifest datasets/multimodal_reasoning.json --start-index 340 --output outputs/reasoning-tail
python score_reasoning.py --manifest datasets/multimodal_reasoning.json \
  --images outputs/reasoning outputs/reasoning-tail
```

The evaluation script uses OpenAI CLIP ViT-B/32 to compare each image with its prompt. It saves the average cosine similarity and all 350 individual scores to `outputs/reasoning/clip_t.json`.

---

## Citation

```bibtex
@inproceedings{zheng2026squeezingcapacitymultimodallarge,
  title={Squeezing Capacity from Multimodal Large Language Models for Subject-driven Generation},
  author={Shuhong Zheng and Aashish Kumar Misraa and Yu-Teng Li and Yu-Jhe Li and Igor Gilitschenski},
  booktitle={NeurIPS},
  year={2026}
}
```

## Acknowledgements

Our model and data code build on [UNO](https://github.com/bytedance/UNO). The source includes the upstream copyright notices and [Apache 2.0 license](LICENSE).
