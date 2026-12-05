# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates. All rights reserved.
# Copyright (c) 2024 Black Forest Labs and The XLabs-AI Team. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os

import numpy as np
import torch
import torchvision.transforms.functional as TVF
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import Compose, Normalize, ToTensor


def pad_to_square(image: torch.Tensor, fill_value: float = 0.0, return_mask: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Pad image to square aspect ratio by adding padding to the shorter side.

    Args:
        image: Tensor of shape (C, H, W)
        fill_value: Value to use for padding (default: 0.0 for black padding)
        return_mask: If True, also return a binary mask indicating valid (non-padded) pixels

    Returns:
        If return_mask=False: Padded square image tensor
        If return_mask=True: Tuple of (padded_image, mask) where mask is 1 for original pixels, 0 for padding
    """
    c, h, w = image.shape

    if h == w:
        if return_mask:
            # No padding needed, all pixels are valid
            mask = torch.ones((1, h, w), dtype=torch.float32)
            # print(f"    pad_to_square: Image already square ({h}x{w}), no padding needed")
            return image, mask
        # print(f"    pad_to_square: Image already square ({h}x{w}), no padding needed")
        return image

    # Calculate padding needed
    max_side = max(h, w)
    pad_h = max_side - h
    pad_w = max_side - w

    # Pad to center the image (equal padding on both sides)
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    # print(f"    pad_to_square: Padding ({h}x{w}) → ({max_side}x{max_side})")
    # print(f"      Padding: top={pad_top}, bottom={pad_bottom}, left={pad_left}, right={pad_right}")

    # Apply padding: (left, right, top, bottom)
    padded_image = TVF.pad(image, [pad_left, pad_top, pad_right, pad_bottom], fill=fill_value)

    if return_mask:
        # Create binary mask: 1 for original image pixels, 0 for padding
        mask = torch.zeros((1, max_side, max_side), dtype=torch.float32)
        mask[:, pad_top:pad_top+h, pad_left:pad_left+w] = 1.0
        valid_ratio = (h * w) / (max_side * max_side) * 100
        # print(f"      Mask created: {valid_ratio:.1f}% valid pixels, {100-valid_ratio:.1f}% padding")
        return padded_image, mask

    return padded_image


def bucket_images(images: list[torch.Tensor], resolution: int = 512, pad_before_resize: bool = True, return_masks: bool = False):
    """
    Process images by optionally padding to square, then resizing to target resolution.

    Args:
        images: List of image tensors
        resolution: Target resolution (default: 512)
        pad_before_resize: If True, pad to square before resizing (default: True)
        return_masks: If True, also return masks indicating valid (non-padded) pixels (default: False)

    Returns:
        If return_masks=False: Batched tensor of processed images
        If return_masks=True: Tuple of (batched images, batched masks)
    """
    # bucket_override=[
    #     # h    w
    #     (256, 768),
    #     (320, 768),
    #     (320, 704),
    #     (384, 640),
    #     (448, 576),
    #     (512, 512),
    #     (576, 448),
    #     (640, 384),
    #     (704, 320),
    #     (768, 320),
    #     (768, 256)
    # ]
    bucket_override = [
        # h    w
        (512, 512)
        # (448, 576)
    ]
    bucket_override = [(int(h / 512 * resolution), int(w / 512 * resolution)) for h, w in bucket_override]
    bucket_override = [(h // 16 * 16, w // 16 * 16) for h, w in bucket_override]

    # Log original image dimensions before any processing
    original_shapes = [img.shape for img in images]
    print(f"📐 BUCKET_IMAGES: Processing {len(images)} images")
    for i, shape in enumerate(original_shapes):
        print(f"  Image {i}: Original shape = {shape} (C={shape[0]}, H={shape[1]}, W={shape[2]})")

    # PAD BEFORE RESIZE: Pad images to square aspect ratio first
    masks = None
    if pad_before_resize:
        print(f"✅ PAD_BEFORE_RESIZE: ENABLED - Padding images to square BEFORE resizing")
        if return_masks:
            # Pad and get masks
            padded_results = [pad_to_square(image, fill_value=0.0, return_mask=True) for image in images]
            images = [result[0] for result in padded_results]
            masks = [result[1] for result in padded_results]
            print(f"  → Generated masks for {len(masks)} images (1=valid, 0=padding)")
        else:
            images = [pad_to_square(image, fill_value=0.0, return_mask=False) for image in images]

        # Log shapes after padding
        padded_shapes = [img.shape for img in images]
        for i, (orig_shape, padded_shape) in enumerate(zip(original_shapes, padded_shapes)):
            aspect_before = orig_shape[1] / orig_shape[2]
            aspect_after = padded_shape[1] / padded_shape[2]
            padding_applied = orig_shape != padded_shape
            print(f"  Image {i}: After padding = {padded_shape} (aspect: {aspect_before:.3f} → {aspect_after:.3f}, {'PADDED' if padding_applied else 'NO PADDING NEEDED'})")
    else:
        print(f"❌ PAD_BEFORE_RESIZE: DISABLED - Skipping padding step")

    aspect_ratios = [image.shape[-2] / image.shape[-1] for image in images]
    mean_aspect_ratio = np.mean(aspect_ratios)

    new_h, new_w = bucket_override[0]
    min_aspect_diff = np.abs(new_h / new_w - mean_aspect_ratio)
    for h, w in bucket_override:
        aspect_diff = np.abs(h / w - mean_aspect_ratio)
        if aspect_diff < min_aspect_diff:
            min_aspect_diff = aspect_diff
            new_h, new_w = h, w

    print(f"🎯 RESIZE TARGET: Resizing to ({new_h}, {new_w})")
    images = [TVF.resize(image, (new_h, new_w)) for image in images]
    images = torch.stack(images, dim=0)

    # Log final shapes after resize
    print(f"  → Final batched image shape: {images.shape} (B={images.shape[0]}, C={images.shape[1]}, H={images.shape[2]}, W={images.shape[3]})")

    if return_masks and masks is not None:
        # Resize masks as well (using nearest neighbor to preserve binary values)
        print(f"🎭 MASK PROCESSING: Resizing masks to match image dimensions")
        masks = [TVF.resize(mask, (new_h, new_w), interpolation=TVF.InterpolationMode.NEAREST) for mask in masks]
        masks = torch.stack(masks, dim=0)
        print(f"  → Final batched mask shape: {masks.shape}")
        print(f"  → Mask statistics: min={masks.min().item():.2f}, max={masks.max().item():.2f}, mean={masks.mean().item():.2f}")
        print(f"✅ COMPLETE: Pad-before-resize with masks SUCCESSFUL\n")
        return images, masks

    print(f"✅ COMPLETE: Pad-before-resize SUCCESSFUL\n")
    return images


def bucket_images_original(images: list[torch.Tensor], resolution: int = 512, pad_before_resize: bool = True, return_masks: bool = False):
    """
    Process images by optionally padding to square, then resizing to target resolution.

    Args:
        images: List of image tensors
        resolution: Target resolution (default: 512)
        pad_before_resize: If True, pad to square before resizing (default: True)
        return_masks: If True, also return masks indicating valid (non-padded) pixels (default: False)

    Returns:
        If return_masks=False: Batched tensor of processed images
        If return_masks=True: Tuple of (batched images, batched masks)
    """
    bucket_override=[
        # h    w
        (256, 768),
        (320, 768),
        (320, 704),
        (384, 640),
        (448, 576),
        (512, 512),
        (576, 448),
        (640, 384),
        (704, 320),
        (768, 320),
        (768, 256)
    ]
    # bucket_override = [
    #     # h    w
    #     (512, 512)
    # ]
    bucket_override = [(int(h / 512 * resolution), int(w / 512 * resolution)) for h, w in bucket_override]
    bucket_override = [(h // 16 * 16, w // 16 * 16) for h, w in bucket_override]

    # Log original image dimensions before any processing
    original_shapes = [img.shape for img in images]
    print(f"📐 BUCKET_IMAGES: Processing {len(images)} images")
    for i, shape in enumerate(original_shapes):
        print(f"  Image {i}: Original shape = {shape} (C={shape[0]}, H={shape[1]}, W={shape[2]})")

    # PAD BEFORE RESIZE: Pad images to square aspect ratio first
    masks = None
    if pad_before_resize:
        print(f"✅ PAD_BEFORE_RESIZE: ENABLED - Padding images to square BEFORE resizing")
        if return_masks:
            # Pad and get masks
            padded_results = [pad_to_square(image, fill_value=0.0, return_mask=True) for image in images]
            images = [result[0] for result in padded_results]
            masks = [result[1] for result in padded_results]
            print(f"  → Generated masks for {len(masks)} images (1=valid, 0=padding)")
        else:
            images = [pad_to_square(image, fill_value=0.0, return_mask=False) for image in images]

        # Log shapes after padding
        padded_shapes = [img.shape for img in images]
        for i, (orig_shape, padded_shape) in enumerate(zip(original_shapes, padded_shapes)):
            aspect_before = orig_shape[1] / orig_shape[2]
            aspect_after = padded_shape[1] / padded_shape[2]
            padding_applied = orig_shape != padded_shape
            print(f"  Image {i}: After padding = {padded_shape} (aspect: {aspect_before:.3f} → {aspect_after:.3f}, {'PADDED' if padding_applied else 'NO PADDING NEEDED'})")
    else:
        print(f"❌ PAD_BEFORE_RESIZE: DISABLED - Skipping padding step")

    aspect_ratios = [image.shape[-2] / image.shape[-1] for image in images]
    mean_aspect_ratio = np.mean(aspect_ratios)

    new_h, new_w = bucket_override[0]
    min_aspect_diff = np.abs(new_h / new_w - mean_aspect_ratio)
    for h, w in bucket_override:
        aspect_diff = np.abs(h / w - mean_aspect_ratio)
        if aspect_diff < min_aspect_diff:
            min_aspect_diff = aspect_diff
            new_h, new_w = h, w

    print(f"🎯 RESIZE TARGET: Resizing to ({new_h}, {new_w})")
    images = [TVF.resize(image, (new_h, new_w)) for image in images]
    images = torch.stack(images, dim=0)

    # Log final shapes after resize
    print(f"  → Final batched image shape: {images.shape} (B={images.shape[0]}, C={images.shape[1]}, H={images.shape[2]}, W={images.shape[3]})")

    if return_masks and masks is not None:
        # Resize masks as well (using nearest neighbor to preserve binary values)
        print(f"🎭 MASK PROCESSING: Resizing masks to match image dimensions")
        masks = [TVF.resize(mask, (new_h, new_w), interpolation=TVF.InterpolationMode.NEAREST) for mask in masks]
        masks = torch.stack(masks, dim=0)
        print(f"  → Final batched mask shape: {masks.shape}")
        print(f"  → Mask statistics: min={masks.min().item():.2f}, max={masks.max().item():.2f}, mean={masks.mean().item():.2f}")
        print(f"✅ COMPLETE: Pad-before-resize with masks SUCCESSFUL\n")
        return images, masks

    print(f"✅ COMPLETE: Pad-before-resize SUCCESSFUL\n")
    return images


class FluxMultiRefDatasetV2(Dataset):
    """
    Multi-reference version of Flux dataset with support for VARIABLE numbers of reference images per sample.

    Key improvements over FluxMultiRefDataset:
    - ✅ Supports variable number of reference images per sample (no assertion on equal counts)
    - ✅ Automatically pads to max number of references in batch
    - ✅ Uses bucket_images_original for target images (no padding, aspect ratio bucketing)
    - ✅ Provides both ref_imgs_mllm and ref_imgs_vae for dual-path processing
    - ✅ Compatible with MLLM + VAE dual-path processing

    Padding strategy:
    - Repeats the last reference image to match the max count in batch
    - Optionally can use first image, random image, or zero padding

    Data format expected in JSON file:
    {
        "prompt": "a photo of person1 and person2",
        "image_paths": ["ref1.jpg", "ref2.jpg", "ref3.jpg"],  # Variable number of refs
        "image_tgt_path": "target.jpg"  # Optional target image for training
    }

    Example:
        Sample 1: 3 reference images
        Sample 2: 1 reference image
        Sample 3: 5 reference images
        → In a batch, all samples will be padded to 5 reference images
    """

    def __init__(self, json_file: str, resolution: int, resolution_ref: int | None = None,
                 return_masks: bool = False, padding_mode: str = "last"):
        """
        Args:
            json_file: Path to JSON file with dataset
            resolution: Target resolution for generated images
            resolution_ref: Resolution for reference images (defaults to same as resolution)
            return_masks: Whether to return masks for ground truth images
            padding_mode: How to pad when samples have fewer refs than max
                         "last" (default): repeat last reference image
                         "first": repeat first reference image
                         "zero": use zero-filled tensor
        """
        super().__init__()
        self.json_file = json_file
        self.resolution = resolution
        self.resolution_ref = resolution_ref if resolution_ref is not None else resolution
        self.image_root = os.path.dirname(json_file)
        self.return_masks = return_masks
        self.padding_mode = padding_mode

        with open(self.json_file, "rt") as f:
            self.data_dicts = json.load(f)

        self.transform = Compose([
            ToTensor(),
            Normalize([0.5], [0.5]),
        ])

        # Analyze dataset to show statistics
        ref_counts = []
        for data_dict in self.data_dicts:
            image_paths = data_dict.get("image_path", data_dict.get("image_paths", []))
            if isinstance(image_paths, str):
                image_paths = [image_paths]
            ref_counts.append(len(image_paths))

        print(f"FluxMultiRefDatasetV2 initialized:")
        print(f"  - Dataset size: {len(self.data_dicts)} samples")
        print(f"  - Target resolution: {resolution}")
        print(f"  - Reference resolution: {self.resolution_ref}")
        print(f"  - Padding mode: {padding_mode}")
        print(f"  - Reference image counts: min={min(ref_counts)}, max={max(ref_counts)}, avg={sum(ref_counts)/len(ref_counts):.1f}")
        print(f"  - Target image processing: bucket_images_original (no padding, aspect ratio bucketing)")
        print(f"  - Reference image processing: TWO versions (MLLM padded + VAE bucketed)")
        print(f"  ✅ Supports VARIABLE number of reference images per sample")

    def __getitem__(self, idx):
        data_dict = self.data_dicts[idx]
        image_paths = data_dict.get("image_path", data_dict.get("image_paths", []))
        if isinstance(image_paths, str):
            image_paths = [image_paths]

        txt = data_dict["prompt"]
        image_tgt_path = data_dict.get("image_tgt_path", None)

        # Load reference images (can be variable number per sample)
        ref_imgs = [
            Image.open(os.path.join(self.image_root, path)).convert("RGB")
            for path in image_paths
        ]
        ref_imgs = [self.transform(img) for img in ref_imgs]

        # Load target image if available
        img = None
        if image_tgt_path is not None:
            img = Image.open(os.path.join(self.image_root, image_tgt_path)).convert("RGB")
            img = self.transform(img)

        return {
            "img": img,
            "txt": txt,
            "ref_imgs": ref_imgs,
        }

    def __len__(self):
        return len(self.data_dicts)

    def collate_fn(self, batch):
        img = [data["img"] for data in batch]
        txt = [data["txt"] for data in batch]
        ref_imgs = [data["ref_imgs"] for data in batch]

        # Find maximum number of reference images in this batch
        max_n_ref = max([len(refs) for refs in ref_imgs])
        ref_counts = [len(refs) for refs in ref_imgs]

        print(f"\n🔧 FluxMultiRefDatasetV2.collate_fn: Processing batch with {len(batch)} samples")
        print(f"   Reference counts: {ref_counts} → padding to max={max_n_ref}")

        # Pad reference images to max_n_ref for samples with fewer references
        padded_ref_imgs = []
        for i, refs in enumerate(ref_imgs):
            if len(refs) < max_n_ref:
                padding_needed = max_n_ref - len(refs)

                if self.padding_mode == "last":
                    # Repeat last reference image
                    padded_refs = refs + [refs[-1]] * padding_needed
                elif self.padding_mode == "first":
                    # Repeat first reference image
                    padded_refs = refs + [refs[0]] * padding_needed
                elif self.padding_mode == "zero":
                    # Use zero-filled tensor
                    zero_tensor = torch.zeros_like(refs[0])
                    padded_refs = refs + [zero_tensor] * padding_needed
                else:
                    raise ValueError(f"Unknown padding_mode: {self.padding_mode}")

                print(f"   Sample {i}: Padded from {len(refs)} to {max_n_ref} refs (mode={self.padding_mode}, +{padding_needed} images)")
            else:
                padded_refs = refs
            padded_ref_imgs.append(padded_refs)

        ref_imgs = padded_ref_imgs

        # Verify all samples now have the same number of reference images
        assert all([len(ref_imgs[0]) == len(ref_imgs[i]) for i in range(len(ref_imgs))]), \
            "All samples in batch must have the same number of reference images after padding"

        n_ref = len(ref_imgs[0])

        # Process ground truth images using bucket_images_original (without padding, aspect ratio bucketing)
        if None not in img:
            print(f"📸 Processing {len(img)} target images with bucket_images_original (no padding)")
            img = bucket_images_original(img, self.resolution, pad_before_resize=False, return_masks=False)
        else:
            print(f"⚠️  Some target images are None, skipping target image processing")

        # Process reference images: TWO VERSIONS
        # 1. ref_imgs_mllm: Padded version for MLLM (pad before resize to square)
        # 2. ref_imgs_vae: Bucketed version for VAE (no padding, aspect ratio bucketing)
        ref_imgs_mllm = []
        ref_imgs_vae = []

        print(f"🖼️  Processing {n_ref} sets of reference images...")
        for i in range(n_ref):
            ref_imgs_i = [refs[i] for refs in ref_imgs]

            # MLLM version: pad to square before resize
            print(f"   Reference set {i+1}/{n_ref}: MLLM version (pad to square)")
            ref_imgs_i_mllm = bucket_images(ref_imgs_i, self.resolution_ref, pad_before_resize=True, return_masks=False)
            ref_imgs_mllm.append(ref_imgs_i_mllm)

            # VAE version: bucket without padding (same as target image processing)
            print(f"   Reference set {i+1}/{n_ref}: VAE version (bucket without padding)")
            ref_imgs_i_vae = bucket_images_original(ref_imgs_i, self.resolution_ref, pad_before_resize=False, return_masks=False)
            ref_imgs_vae.append(ref_imgs_i_vae)

        result = {
            "txt": txt,
            "img": img,
            "ref_imgs": ref_imgs_mllm,      # Padded version for MLLM
            "ref_imgs_vae": ref_imgs_vae,   # Bucketed version for VAE
        }

        return result
