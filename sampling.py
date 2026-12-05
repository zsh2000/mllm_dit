# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Literal
from tqdm import tqdm
from uno.flux.model import Flux
import logging
import torch
from torchvision import transforms
from PIL import Image
from einops import rearrange, repeat
from accelerate import Accelerator
from transformers import AutoProcessor, AutoModelForImageTextToText
from uno.flux.sampling import denoise, get_noise, get_schedule, unpack
from uno.flux.util import load_clip, load_flow_model, load_ae

logger = logging.getLogger(__name__)

def get_models(name: str, device, offload: bool=False, internvl_model_path: str = "OpenGVLab/InternVL3-8B-hf"):
    # CORRECT: Load InternVL3 using official HuggingFace template approach
    # Use AutoProcessor + AutoModelForImageTextToText for proper multimodal handling

    logger.info(f"Loading InternVL3 model and processor from {internvl_model_path}...")

    # Load processor and model using official template
    processor = AutoProcessor.from_pretrained(internvl_model_path)
    internvl = AutoModelForImageTextToText.from_pretrained(
        internvl_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2"
    )  # Let DeepSpeed handle device placement

    logger.info(f"✅ InternVL3 model loaded: {type(internvl).__name__}")
    logger.info(f"✅ InternVL3 processor loaded: {type(processor).__name__}")
    logger.info(f"Model config: {internvl.config.architectures}")

    clip = load_clip(device)
    model = load_flow_model(name, device="cpu")
    vae = load_ae(name, device="cpu" if offload else device)
    return model, vae, internvl, clip, processor


def prepare_internvl_inputs(processor, prompts, ref_imgs=None, max_length=512, tasks=None, eval_mode=None, device="cuda", use_text_flags=None, use_image_flags=None, image_dropout_strategy="remove"):
    """
    CORRECT InternVL3 input preparation using official HuggingFace template approach.

    Uses processor.apply_chat_template() to properly handle multimodal input formatting,
    which automatically manages image tokens, text sequences, and proper tensor shapes.

    CRITICAL: For DeepSpeed trace cache compatibility, this function ALWAYS creates the same
    computation graph structure regardless of dropout. All samples are processed as multimodal
    with image tokens, but dropped images are replaced with blank/masked images.

    MULTI-SUBJECT SUPPORT: Handles multiple reference images per sample. ref_imgs can be:
    - List[PIL.Image]: Single reference image per sample (batch_size length)
    - List[List[PIL.Image]]: Multiple reference images per sample (batch_size x num_refs)

    Args:
        processor: InternVL3 processor (AutoProcessor)
        prompts: List of text prompts
        ref_imgs: Reference images - either List[PIL.Image] or List[List[PIL.Image]]
                 - Single image per sample: [img0, img1, img2, ...]
                 - Multiple images per sample: [[img0_ref0, img0_ref1], [img1_ref0, img1_ref1], ...]
        max_length: Maximum sequence length
        tasks: List of task types ("T2I" or "I2I")
        eval_mode: Evaluation mode
        device: Device for tensors
        use_text_flags: List of booleans indicating which prompts should use text input
                       If None, all prompts will use text input
        use_image_flags: List of booleans indicating which prompts should use image input
                        If None, all prompts will use image input (if available)
        image_dropout_strategy: How to handle dropped images ("remove", "zeros", "ones", "noise")

    Returns:
        dict: Contains processed inputs ready for model forward pass
    """
    logger.debug(f"prepare_internvl_inputs: Processing {len(prompts)} prompts with official HuggingFace template")

    # Detect if ref_imgs contains multiple images per sample
    num_refs_per_sample = 0
    if ref_imgs is not None and len(ref_imgs) > 0:
        # Check if first element is a list (multiple refs) or single image
        if isinstance(ref_imgs[0], list):
            num_refs_per_sample = len(ref_imgs[0])
            logger.debug(f"prepare_internvl_inputs: Multi-subject mode - {num_refs_per_sample} reference images per sample")
        else:
            num_refs_per_sample = 1
            logger.debug(f"prepare_internvl_inputs: Single reference image per sample")

    logger.debug(f"prepare_internvl_inputs: strategy={image_dropout_strategy}")

    if use_text_flags is not None:
        text_kept_count = sum(use_text_flags)
        logger.debug(f"prepare_internvl_inputs: {text_kept_count}/{len(use_text_flags)} samples will use text input")

    if use_image_flags is not None:
        image_kept_count = sum(use_image_flags)
        logger.debug(f"prepare_internvl_inputs: {image_kept_count}/{len(use_image_flags)} samples will use image input")

    batch_size = len(prompts)

    # Create a clean dummy image (448x448 black image)
    # This is more reliable than external URLs and avoids EXIF metadata issues
    def create_dummy_image():
        from PIL import Image
        # Create 448x448 black image with absolutely no metadata to avoid EXIF issues
        dummy_img = Image.new("RGB", (448, 448), color="black")
        return dummy_img

    # Cache the dummy image to avoid recreating it for each call
    if not hasattr(prepare_internvl_inputs, '_dummy_image'):
        prepare_internvl_inputs._dummy_image = create_dummy_image()

    # STEP 1: Create messages in official HuggingFace format
    messages_list = []

    for i, prompt in enumerate(prompts):
        # Check if this prompt should use text input
        should_use_text = True
        if use_text_flags is not None:
            should_use_text = i < len(use_text_flags) and use_text_flags[i]

        # Check if this prompt should use image input
        should_use_image = True
        if use_image_flags is not None:
            should_use_image = i < len(use_image_flags) and use_image_flags[i]

        # Determine if this sample should use real images based on eval_mode and dropout
        should_use_real_image = False
        if eval_mode in ["text+image", "image-only"]:
            should_use_real_image = True
        elif eval_mode is None:  # Training mode - check dropout flags
            should_use_real_image = should_use_image

        # Create message content
        content = []

        # MULTI-SUBJECT SUPPORT: Add all reference images for this sample
        # CRITICAL: Always add images to ensure consistent DeepSpeed parameter usage
        # This prevents "inflight params" errors by ensuring all batches use InternVL vision parameters
        if should_use_real_image and ref_imgs and i < len(ref_imgs):
            # Get reference images for this sample (could be single image or list of images)
            sample_ref_imgs = ref_imgs[i]

            # Normalize to list format
            if not isinstance(sample_ref_imgs, list):
                sample_ref_imgs = [sample_ref_imgs]

            # Add all reference images for this sample
            for ref_idx, ref_img in enumerate(sample_ref_imgs):
                if ref_img is not None:
                    # Apply image dropout strategy for training mode
                    if not should_use_image and eval_mode is None:
                        # Apply dropout strategy to modify the image content
                        if image_dropout_strategy == "zeros":
                            # Create black image
                            from PIL import Image
                            dropout_image = Image.new("RGB", (448, 448), color="black")
                            content.append({"type": "image", "image": dropout_image})
                            logger.debug(f"Sample {i}, Ref {ref_idx}: Added black image (zeros dropout strategy)")
                        elif image_dropout_strategy == "ones":
                            # Create white image
                            from PIL import Image
                            dropout_image = Image.new("RGB", (448, 448), color="white")
                            content.append({"type": "image", "image": dropout_image})
                            logger.debug(f"Sample {i}, Ref {ref_idx}: Added white image (ones dropout strategy)")
                        elif image_dropout_strategy == "noise":
                            # Create noise image (random pixels)
                            import numpy as np
                            from PIL import Image
                            noise_array = np.random.randint(0, 256, (448, 448, 3), dtype=np.uint8)
                            dropout_image = Image.fromarray(noise_array)
                            content.append({"type": "image", "image": dropout_image})
                            logger.debug(f"Sample {i}, Ref {ref_idx}: Added noise image (noise dropout strategy)")
                        else:  # "remove" or any other strategy - use dummy image
                            dummy_image = prepare_internvl_inputs._dummy_image
                            content.append({"type": "image", "image": dummy_image})
                            logger.debug(f"Sample {i}, Ref {ref_idx}: Added dummy image (remove dropout strategy)")
                    else:
                        # Use real reference image
                        content.append({"type": "image", "image": ref_img})
                        logger.debug(f"Sample {i}, Ref {ref_idx}: Added real reference image")
                else:
                    # Add dummy image if reference is None
                    dummy_image = prepare_internvl_inputs._dummy_image
                    content.append({"type": "image", "image": dummy_image})
                    logger.debug(f"Sample {i}, Ref {ref_idx}: Added dummy image (ref is None)")
        else:
            # Add dummy images to maintain consistent computation graph
            # Use the expected number of reference images per sample
            num_dummy_images = num_refs_per_sample if num_refs_per_sample > 0 else 1
            for ref_idx in range(num_dummy_images):
                dummy_image = prepare_internvl_inputs._dummy_image
                content.append({"type": "image", "image": dummy_image})
                logger.debug(f"Sample {i}, Ref {ref_idx}: Added dummy 448x448 black image for DeepSpeed consistency")

        # Handle eval_mode specific text processing
        if eval_mode == "image-only" and should_use_image:
            # For image-only mode, always use template text regardless of should_use_text flag
            text_content = "Reconstruct the image:"
        else:
            # Get the text prompt (or empty string for dropped samples)
            text_content = prompt if should_use_text else ""

        content.append({"type": "text", "text": text_content})

        # Create message structure
        message = [{"role": "user", "content": content}]
        messages_list.append(message)

    logger.debug(f"prepare_internvl_inputs: Created {len(messages_list)} message structures")

    # STEP 2: Apply chat template using processor with robust error handling
    try:
        inputs = processor.apply_chat_template(
            messages_list,
            padding=True,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        )

        # FIXED: Ensure proper device placement with correct dtypes
        for key in inputs:
            if isinstance(inputs[key], torch.Tensor):
                if inputs[key].dtype in [torch.int32, torch.int64]:
                    # Keep integer types as they are, just move to device
                    inputs[key] = inputs[key].to(device)
                else:
                    # Convert float types to bfloat16 and move to device
                    inputs[key] = inputs[key].to(device, dtype=torch.bfloat16)

        logger.debug(f"prepare_internvl_inputs: Chat template applied successfully")
        logger.debug(f"  Input keys: {list(inputs.keys())}")
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                logger.debug(f"  {key}: shape {value.shape}, dtype {value.dtype}")

        return inputs

    except UnicodeDecodeError as e:
        logger.error(f"prepare_internvl_inputs: EXIF/XMP Unicode error - corrupted image metadata: {e}")
        logger.error(f"  This is usually caused by corrupted EXIF data in training images")
        logger.error(f"  Attempting fallback with dummy images for all samples...")

        # Fallback: Replace all images with dummy images to avoid the EXIF issue
        fallback_messages = []
        for i, (msg_list, prompt) in enumerate(zip(messages_list, prompts)):
            # Create fallback message with only dummy image and text
            fallback_content = [
                {"type": "image", "image": prepare_internvl_inputs._dummy_image},
                {"type": "text", "text": prompt}
            ]

            fallback_message = [{"role": "user", "content": fallback_content}]
            fallback_messages.append(fallback_message)

            logger.warning(f"  Sample {i}: Using dummy image due to EXIF error")

        # Retry with fallback messages
        try:
            inputs = processor.apply_chat_template(
                fallback_messages,
                padding=True,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            )

            # Apply device placement
            for key in inputs:
                if isinstance(inputs[key], torch.Tensor):
                    if inputs[key].dtype in [torch.int32, torch.int64]:
                        inputs[key] = inputs[key].to(device)
                    else:
                        inputs[key] = inputs[key].to(device, dtype=torch.bfloat16)

            logger.warning(f"prepare_internvl_inputs: Fallback successful - using dummy images for all samples")
            return inputs

        except Exception as fallback_error:
            logger.error(f"prepare_internvl_inputs: Fallback also failed: {fallback_error}")
            raise

    except Exception as e:
        logger.error(f"prepare_internvl_inputs: Failed to apply chat template: {e}")
        logger.error(f"  This may indicate issues with image loading or message formatting")
        raise

def pad_truncate_embeddings(embeddings, target_length=512):
    """Pad or truncate embeddings to target length, similar to T5 processing"""
    batch_size, seq_len, hidden_dim = embeddings.shape

    if seq_len == target_length:
        return embeddings
    elif seq_len > target_length:
        # Truncate
        return embeddings[:, :target_length, :]
    else:
        # Pad with zeros
        padding = torch.zeros(batch_size, target_length - seq_len, hidden_dim,
                            dtype=embeddings.dtype, device=embeddings.device)
        return torch.cat([embeddings, padding], dim=1)

def identify_image_token_ids(processor):
    """
    Identify image token IDs from InternVL processor/tokenizer.
    Based on the reference implementation for robust token identification.

    Args:
        processor: InternVL processor containing tokenizer

    Returns:
        set: Set of image token IDs
    """
    image_token_ids = set()
    tok = getattr(processor, 'tokenizer', None)
    if tok is None:
        raise RuntimeError("InternVL processor has no tokenizer; cannot identify image tokens")

    # 1) Look through special tokens
    special_tokens = []
    if hasattr(tok, 'additional_special_tokens') and tok.additional_special_tokens is not None:
        special_tokens += list(tok.additional_special_tokens)
    if hasattr(tok, 'all_special_tokens') and tok.all_special_tokens is not None:
        special_tokens += list(tok.all_special_tokens)
    for t in special_tokens:
        if isinstance(t, str) and ('image' in t.lower() or 'img' in t.lower()):
            tid = tok.convert_tokens_to_ids(t)
            if tid is not None and tid != getattr(tok, 'unk_token_id', -1):
                image_token_ids.add(int(tid))

    # 2) Look through added vocab
    if hasattr(tok, 'get_added_vocab'):
        for t in getattr(tok, 'get_added_vocab')().keys():
            if isinstance(t, str) and ('image' in t.lower() or 'img' in t.lower()):
                tid = tok.convert_tokens_to_ids(t)
                if tid is not None and tid != getattr(tok, 'unk_token_id', -1):
                    image_token_ids.add(int(tid))

    # 3) Direct attributes if available
    for attr in ['image_token_id', 'img_token_id']:
        if hasattr(tok, attr):
            tid = getattr(tok, attr)
            if isinstance(tid, int):
                image_token_ids.add(tid)

    if not image_token_ids:
        raise RuntimeError("Failed to detect any image placeholder token ids in tokenizer; aborting to ensure image-token pathway is used")

    return image_token_ids

def process_all_hidden_states_with_dual_layerwise_pooling(dit, all_hidden_states, input_ids, processor, device):
    """
    Process all hidden states from MLLM through dual layerwise attention pooling.
    Uses separate LAP modules for text tokens and image tokens, combining them afterward.
    If dual LAP is not available, falls back to single LAP or last layer only.

    Args:
        dit: The Flux model with optional dual layerwise attention pooling modules
        all_hidden_states: List/tuple of hidden states from all MLLM layers
        input_ids: Token IDs to identify text vs image tokens
        processor: InternVL processor for token identification
        device: Device for computation

    Returns:
        torch.Tensor: Pooled embeddings with shape (batch_size, seq_len, hidden_dim)
    """
    # Check if dual LAP is available
    has_text_lap = hasattr(dit, 'text_layerwise_attention_pooling') and dit.text_layerwise_attention_pooling is not None
    has_image_lap = hasattr(dit, 'image_layerwise_attention_pooling') and dit.image_layerwise_attention_pooling is not None

    logger.info(f"🎯 DUAL LAP AVAILABILITY CHECK:")
    logger.info(f"   🖼️  Image LAP available: {has_image_lap}")
    logger.info(f"   📝 Text LAP available: {has_text_lap}")

    if not (has_text_lap and has_image_lap):
        # Fallback to single LAP if available
        if hasattr(dit, 'layerwise_attention_pooling') and dit.layerwise_attention_pooling is not None:
            logger.info("⚠️  Dual LAP not available, falling back to single LAP")
            return process_single_layerwise_pooling(dit, all_hidden_states, device)
        else:
            logger.info("⚠️  No layerwise attention pooling available, using last layer only")
            return all_hidden_states[-1]

    logger.info("✅ DUAL LAP MODULES AVAILABLE - proceeding with dual processing")

    # Stack all hidden states: List[(batch_size, seq_len, hidden_dim)] -> (batch_size, seq_len, num_layers, hidden_dim)
    stacked_states = torch.stack(all_hidden_states, dim=2)  # Stack along layer dimension
    batch_size, seq_len, num_layers, hidden_dim = stacked_states.shape

    logger.debug(f"Dual LAP input: batch_size={batch_size}, seq_len={seq_len}, num_layers={num_layers}, hidden_dim={hidden_dim}")

    # CRITICAL: Verify layer count matches expectations for both LAP modules
    expected_layers_text = len(dit.text_layerwise_attention_pooling.input_layer_indices)
    expected_layers_image = len(dit.image_layerwise_attention_pooling.input_layer_indices)

    if num_layers != expected_layers_text or num_layers != expected_layers_image:
        logger.error(f"❌ LAYER COUNT MISMATCH!")
        logger.error(f"   Expected text LAP: {expected_layers_text} layers")
        logger.error(f"   Expected image LAP: {expected_layers_image} layers")
        logger.error(f"   Actual: {num_layers} hidden states from InternVL")
        logger.error(f"   🔄 Falling back to using last layer only")
        return all_hidden_states[-1]

    # Identify image token IDs
    try:
        image_token_ids = identify_image_token_ids(processor)
        logger.debug(f"Identified image token IDs: {image_token_ids}")
    except Exception as e:
        logger.error(f"Failed to identify image tokens: {e}")
        logger.error(f"Falling back to single LAP or last layer")
        if hasattr(dit, 'layerwise_attention_pooling') and dit.layerwise_attention_pooling is not None:
            return process_single_layerwise_pooling(dit, all_hidden_states, device)
        else:
            return all_hidden_states[-1]

    # Build mask of image token positions
    image_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for tok_id in image_token_ids:
        image_mask = image_mask | (input_ids == tok_id)

    text_mask = ~image_mask  # Text tokens are the complement of image tokens

    # Check if we have both types of tokens
    has_image_tokens = image_mask.any().item()
    has_text_tokens = text_mask.any().item()

    # Count tokens for detailed debugging
    num_image_tokens = image_mask.sum().item()
    num_text_tokens = text_mask.sum().item()
    total_tokens = batch_size * seq_len

    logger.info(f"🔍 DUAL LAP TOKEN DISTRIBUTION:")
    logger.info(f"   📊 Total tokens: {total_tokens} (batch_size={batch_size}, seq_len={seq_len})")
    logger.info(f"   🖼️  Image tokens: {num_image_tokens} ({100.0 * num_image_tokens / total_tokens:.1f}%)")
    logger.info(f"   📝 Text tokens: {num_text_tokens} ({100.0 * num_text_tokens / total_tokens:.1f}%)")
    logger.info(f"   ✅ Has image tokens: {has_image_tokens}")
    logger.info(f"   ✅ Has text tokens: {has_text_tokens}")

    if not has_image_tokens and not has_text_tokens:
        logger.warning("No tokens identified, falling back to last layer")
        return all_hidden_states[-1]

    # Memory usage tracking
    if torch.cuda.is_available():
        memory_before = torch.cuda.memory_allocated() / 1024**3  # GB
        logger.debug(f"Memory before dual LAP: {memory_before:.2f}GB")

    # Process tokens through appropriate LAP modules
    final_output = all_hidden_states[-1].clone()  # Start with last layer as base

    try:
        # Process image tokens if present
        if has_image_tokens:
            # Extract image token positions
            image_positions = image_mask.nonzero(as_tuple=True)  # Returns (batch_indices, seq_indices)
            if len(image_positions[0]) > 0:
                # Reshape stacked states for image LAP processing
                reshaped_input = stacked_states.view(batch_size * seq_len, num_layers, hidden_dim)

                # Get image token embeddings
                image_token_indices = image_positions[0] * seq_len + image_positions[1]  # Flatten indices
                image_token_states = reshaped_input[image_token_indices]  # (num_image_tokens, num_layers, hidden_dim)

                logger.info(f"🖼️  IMAGE LAP PROCESSING:")
                logger.info(f"   📍 Image token positions found: {len(image_positions[0])}")
                logger.info(f"   📦 Image token states shape: {image_token_states.shape}")
                logger.info(f"   🔧 Feeding {image_token_states.shape[0]} image tokens to image LAP module")

                # Process through image LAP
                image_pooled = dit.image_layerwise_attention_pooling(image_token_states)  # (num_image_tokens, 1, hidden_dim)
                image_pooled = image_pooled.squeeze(1)  # (num_image_tokens, hidden_dim)

                logger.info(f"   ✅ Image LAP output shape: {image_pooled.shape}")

                # Update final output with image token results
                final_output[image_positions] = image_pooled

                logger.info(f"   🎯 Successfully processed {len(image_token_indices)} image tokens through image LAP")

        # Process text tokens if present
        if has_text_tokens:
            # Extract text token positions
            text_positions = text_mask.nonzero(as_tuple=True)  # Returns (batch_indices, seq_indices)
            if len(text_positions[0]) > 0:
                # Reshape stacked states for text LAP processing
                reshaped_input = stacked_states.view(batch_size * seq_len, num_layers, hidden_dim)

                # Get text token embeddings
                text_token_indices = text_positions[0] * seq_len + text_positions[1]  # Flatten indices
                text_token_states = reshaped_input[text_token_indices]  # (num_text_tokens, num_layers, hidden_dim)

                logger.info(f"📝 TEXT LAP PROCESSING:")
                logger.info(f"   📍 Text token positions found: {len(text_positions[0])}")
                logger.info(f"   📦 Text token states shape: {text_token_states.shape}")
                logger.info(f"   🔧 Feeding {text_token_states.shape[0]} text tokens to text LAP module")

                # Process through text LAP
                text_pooled = dit.text_layerwise_attention_pooling(text_token_states)  # (num_text_tokens, 1, hidden_dim)
                text_pooled = text_pooled.squeeze(1)  # (num_text_tokens, hidden_dim)

                logger.info(f"   ✅ Text LAP output shape: {text_pooled.shape}")

                # Update final output with text token results
                final_output[text_positions] = text_pooled

                logger.info(f"   🎯 Successfully processed {len(text_token_indices)} text tokens through text LAP")

    except Exception as e:
        logger.error(f"Dual layerwise attention pooling failed: {e}")
        logger.error(f"Falling back to single LAP or last layer")
        if hasattr(dit, 'layerwise_attention_pooling') and dit.layerwise_attention_pooling is not None:
            return process_single_layerwise_pooling(dit, all_hidden_states, device)
        else:
            return all_hidden_states[-1]

    # Memory usage tracking
    if torch.cuda.is_available():
        memory_after = torch.cuda.memory_allocated() / 1024**3  # GB
        logger.debug(f"Memory after dual LAP: {memory_after:.2f}GB")

    # Final summary of dual LAP processing
    logger.info(f"🎉 DUAL LAP PROCESSING COMPLETE:")
    logger.info(f"   🖼️  Image tokens processed: {num_image_tokens}")
    logger.info(f"   📝 Text tokens processed: {num_text_tokens}")
    logger.info(f"   📊 Total tokens processed: {num_image_tokens + num_text_tokens}/{total_tokens}")
    logger.info(f"   🔄 Final output shape: {final_output.shape}")

    return final_output

def process_single_layerwise_pooling(dit, all_hidden_states, device):
    """
    Process all hidden states through single layerwise attention pooling (fallback).
    This is the original implementation used as a fallback when dual LAP is not available.

    Args:
        dit: The Flux model with layerwise_attention_pooling module
        all_hidden_states: List/tuple of hidden states from all MLLM layers
        device: Device for computation

    Returns:
        torch.Tensor: Pooled embeddings with shape (batch_size, seq_len, hidden_dim)
    """
    # Stack all hidden states: List[(batch_size, seq_len, hidden_dim)] -> (batch_size, seq_len, num_layers, hidden_dim)
    stacked_states = torch.stack(all_hidden_states, dim=2)  # Stack along layer dimension
    batch_size, seq_len, num_layers, hidden_dim = stacked_states.shape

    total_tokens = batch_size * seq_len

    logger.info(f"🔧 SINGLE LAP FALLBACK PROCESSING:")
    logger.info(f"   📊 Total tokens: {total_tokens} (batch_size={batch_size}, seq_len={seq_len})")
    logger.info(f"   📚 Processing ALL tokens together (no text/image separation)")
    logger.info(f"   🏗️  Input shape: batch_size={batch_size}, seq_len={seq_len}, num_layers={num_layers}, hidden_dim={hidden_dim}")

    logger.debug(f"Single LAP input: batch_size={batch_size}, seq_len={seq_len}, num_layers={num_layers}, hidden_dim={hidden_dim}")

    # CRITICAL: Verify layer count matches expectations
    expected_layers = len(dit.layerwise_attention_pooling.input_layer_indices)
    if num_layers != expected_layers:
        logger.error(f"❌ LAYER COUNT MISMATCH!")
        logger.error(f"   Expected: {expected_layers} hidden states")
        logger.error(f"   Actual: {num_layers} hidden states from InternVL")
        logger.error(f"   🔄 Falling back to using last layer only")
        return all_hidden_states[-1]

    # Reshape for layerwise attention pooling: (batch_size * seq_len, num_layers, hidden_dim)
    reshaped_input = stacked_states.view(batch_size * seq_len, num_layers, hidden_dim)

    # Apply layerwise attention pooling with error handling
    try:
        pooled_output = dit.layerwise_attention_pooling(reshaped_input)  # (batch_size * seq_len, 1, hidden_dim)

        # Verify output shape
        expected_shape = (batch_size * seq_len, 1, hidden_dim)
        if pooled_output.shape != expected_shape:
            logger.error(f"Layerwise pooling output shape mismatch! Expected {expected_shape}, got {pooled_output.shape}")
            raise ValueError(f"Layerwise pooling output shape mismatch")

    except Exception as e:
        logger.error(f"Layerwise attention pooling failed: {e}")
        logger.error(f"Falling back to using last layer only")
        return all_hidden_states[-1]

    # Reshape back: (batch_size * seq_len, 1, hidden_dim) -> (batch_size, seq_len, hidden_dim)
    pooled_output = pooled_output.squeeze(1)  # Remove the layer dimension (now 1)
    final_output = pooled_output.view(batch_size, seq_len, hidden_dim)

    # Memory usage tracking
    if torch.cuda.is_available():
        memory_after = torch.cuda.memory_allocated() / 1024**3  # GB
        logger.debug(f"Memory after layerwise pooling: {memory_after:.2f}GB")

    logger.info(f"🎉 SINGLE LAP PROCESSING COMPLETE:")
    logger.info(f"   📝 All tokens processed together: {total_tokens}")
    logger.info(f"   🔄 Final output shape: {final_output.shape}")

    logger.debug(f"Layerwise pooling completed: input_layers={num_layers}, output_shape={final_output.shape}")
    return final_output

def get_text_only_embeddings_training_style(processor, internvl, prompts, device, max_length=512):
    """
    Generate text-only embeddings using InternVL with training-style approach.
    Creates text-only multimodal messages instead of bypassing the processor.
    """
    # Create text-only inputs for InternVL using the same approach as prepare_internvl_inputs
    # but with use_image_flags all set to False
    use_image_flags = [False] * len(prompts)

    internvl_inputs = prepare_internvl_inputs(
        processor,
        prompts,
        ref_imgs=None,
        max_length=max_length,
        device=device,
        use_image_flags=use_image_flags,
        image_dropout_strategy="remove"
    )

    with torch.no_grad():
        outputs = internvl(**internvl_inputs, output_hidden_states=True)
        all_hidden_states = outputs.hidden_states
        text_embeddings = all_hidden_states[-1]  # Use last layer for text-only

    return text_embeddings

def determine_timestep_phase(timestep: float, early_threshold: float = 0.7, late_threshold: float = 0.3):
    """
    Determine which phase of denoising we're in based on timestep.

    Args:
        timestep: Current timestep (0.0 to 1.0, where 1.0 is most noisy)
        early_threshold: Threshold above which we consider "early" phase
        late_threshold: Threshold below which we consider "late" phase

    Returns:
        str: "early", "middle", or "late"
    """
    if timestep > early_threshold:
        return "early"
    elif timestep <= late_threshold:
        return "late"
    else:
        return "middle"

def denoise_timestep_aware(
    model,
    # Original denoise parameters
    img,
    img_ids,
    txt,
    txt_ids,
    vec,
    timesteps,
    guidance: float = 4.0,
    ref_img=None,
    ref_img_ids=None,
    ref_img_unconditional=None,  # Add unconditional reference images for CFG
    early_cfg_scale: float = 1.0,  # CFG scale for early stage (MLLM only denoising)
    middle_cfg_scale: float = 1.0,  # CFG scale for middle stage (MLLM + VAE denoising)
    late_cfg_scale: float = 1.0,  # CFG scale for late stage (VAE only denoising)
    # Additional parameters for timestep-aware processing
    processor=None,
    internvl=None,
    prompts=None,
    device=None,
    early_threshold: float = 0.7,
    late_threshold: float = 0.3,
    enable_timestep_awareness: bool = True,
    verbose: bool = False,
):
    """
    Timestep-aware denoising function with phase-specific CFG support for InternVL.

    Phase-specific CFG behavior:
    - Early phase: CFG applied to MLLM (multimodal vs text-only), VAE zero-masked
    - Middle phase: CFG applied to both MLLM and VAE simultaneously
    - Late phase: CFG applied to VAE (conditional vs unconditional), MLLM text-only
    """
    temp_img = torch.clone(img)

    # If timestep awareness is disabled, use standard denoising
    if not enable_timestep_awareness:
        from uno.flux.sampling import denoise
        result = denoise(
            model, img, img_ids, txt, txt_ids, vec, timesteps, guidance,
            ref_img, ref_img_ids
        )
        return result

    # DEBUG: Log timestep range and thresholds
    logger.info(f"🔍 TIMESTEP-AWARE DEBUG INFO:")
    logger.info(f"  Timestep range: {timesteps[0]:.3f} to {timesteps[-1]:.3f}")
    logger.info(f"  Early threshold: {early_threshold} (timesteps > {early_threshold} = MLLM only)")
    logger.info(f"  Late threshold: {late_threshold} (timesteps < {late_threshold} = VAE only)")
    logger.info(f"  Middle range: {late_threshold} <= timesteps <= {early_threshold} (Both)")
    logger.info(f"  Early CFG scale: {early_cfg_scale}")
    logger.info(f"  Middle CFG scale: {middle_cfg_scale}")
    logger.info(f"  Late CFG scale: {late_cfg_scale}")
    logger.info(f"  Number of denoising steps: {len(timesteps)-1}")

    # Validate threshold logic
    if early_threshold <= late_threshold:
        logger.warning(f"⚠️ THRESHOLD ISSUE: early_threshold ({early_threshold}) <= late_threshold ({late_threshold})")
        logger.warning(f"   This may cause unexpected phase behavior!")

    # Prepare text-only embeddings for late phase using training-style approach
    text_only_embeddings = None
    if processor is not None and internvl is not None and prompts is not None:
        logger.info(f"🔧 Preparing text-only embeddings for late phase...")
        text_only_embeddings = get_text_only_embeddings_training_style(processor, internvl, prompts, device)
        # Pad to match original txt dimensions
        text_only_embeddings = pad_truncate_embeddings(text_only_embeddings, txt.shape[1])
        # Ensure correct batch size
        batch_size = txt.shape[0]
        if text_only_embeddings.shape[0] == 1 and batch_size > 1:
            text_only_embeddings = text_only_embeddings.repeat(batch_size, 1, 1)
        logger.info(f"   Text-only embeddings shape: {text_only_embeddings.shape}")
    else:
        logger.warning(f"⚠️ No text-only embeddings prepared - late phase will use original embeddings")

    # Store original conditioning for reference
    original_txt = txt
    original_ref_img = ref_img
    original_ref_img_ids = ref_img_ids

    logger.info(f"📝 Original conditioning shapes:")
    logger.info(f"   txt: {original_txt.shape if original_txt is not None else None}")
    logger.info(f"   ref_img: {len(original_ref_img) if original_ref_img is not None else 0} images")

    # For early phase VAE dropout, we need to create zero-masked versions
    # Following the exact training pattern: zero out batch elements
    zero_masked_ref_img = None
    zero_masked_ref_img_unconditional = None
    zero_masked_ref_img_ids = None
    if original_ref_img is not None:
        logger.info(f"🚫 Creating zero-masked VAE reference images for early phase...")
        # Create zero-masked version following training dropout pattern
        zero_masked_ref_img = []
        zero_masked_ref_img_unconditional = []
        for i, ref_img_tensor in enumerate(original_ref_img):
            # Apply zero-masking to all batch elements (training VAE dropout style)
            zero_masked_tensor = torch.zeros_like(ref_img_tensor)
            zero_masked_ref_img.append(zero_masked_tensor)
            zero_masked_ref_img_unconditional.append(zero_masked_tensor)  # Also zero for unconditional
            logger.debug(f"   Zero-masked ref_img[{i}]: {zero_masked_tensor.shape}")
        zero_masked_ref_img = tuple(zero_masked_ref_img)
        zero_masked_ref_img_unconditional = tuple(zero_masked_ref_img_unconditional)
        zero_masked_ref_img_ids = original_ref_img_ids  # IDs remain the same
        logger.info(f"   Created {len(zero_masked_ref_img)} zero-masked reference images")

    i = 0
    guidance_vec = torch.full((img.shape[0],), guidance, device=img.device, dtype=img.dtype)

    # Count phases for statistics
    phase_counts = {"early": 0, "middle": 0, "late": 0}

    logger.info(f"🎯 Starting timestep-aware denoising with CFG...")

    for t_curr, t_prev in tqdm(zip(timesteps[:-1], timesteps[1:]), total=len(timesteps) - 1):
        # Determine current phase
        phase = determine_timestep_phase(t_curr, early_threshold, late_threshold)
        phase_counts[phase] += 1

        if verbose or i % 5 == 0:  # Log every 5th step or if verbose
            logger.info(f"Step {i:2d}: timestep={t_curr:.3f} → phase={phase}")

        # Prepare conditioning for unified CFG (both VAE and MLLM) based on phase
        if phase == "early":
            # Early phase: CFG on MLLM (multimodal vs text-only), VAE zero-masked
            mllm_conditional = original_txt  # Use full multimodal embeddings
            mllm_unconditional = text_only_embeddings if text_only_embeddings is not None else original_txt
            vae_conditional = zero_masked_ref_img if zero_masked_ref_img is not None else None
            vae_unconditional = zero_masked_ref_img_unconditional if zero_masked_ref_img_unconditional is not None else None
            vae_ids = zero_masked_ref_img_ids if zero_masked_ref_img_ids is not None else None

            if verbose or i % 10 == 0:
                logger.info(f"   → Early phase: MLLM CFG (multimodal vs text-only) + VAE zero-masked")
        elif phase == "middle":
            # Middle phase: CFG on both MLLM (multimodal vs text-only) AND VAE (conditional vs unconditional)
            mllm_conditional = original_txt  # Use full multimodal embeddings
            mllm_unconditional = text_only_embeddings if text_only_embeddings is not None else original_txt
            vae_conditional = original_ref_img  # Use VAE visual input
            vae_unconditional = ref_img_unconditional  # Use unconditional VAE visual input
            vae_ids = original_ref_img_ids

            if verbose or i % 10 == 0:
                logger.info(f"   → Middle phase: MLLM CFG (multimodal vs text-only) + VAE CFG (conditional vs unconditional)")
        else:  # late phase
            # Late phase: MLLM text-only, CFG on VAE (conditional vs unconditional)
            mllm_conditional = text_only_embeddings if text_only_embeddings is not None else original_txt
            mllm_unconditional = text_only_embeddings if text_only_embeddings is not None else original_txt
            vae_conditional = original_ref_img  # Use VAE visual input
            vae_unconditional = ref_img_unconditional  # Use unconditional VAE visual input
            vae_ids = original_ref_img_ids

            if verbose or i % 10 == 0:
                txt_type = "text-only" if text_only_embeddings is not None else "original"
                logger.info(f"   → Late phase: MLLM {txt_type} + VAE CFG (conditional vs unconditional)")

        # Determine current CFG scale based on phase
        if phase == "early":
            current_cfg_scale = early_cfg_scale
        elif phase == "middle":
            current_cfg_scale = middle_cfg_scale
        else:  # late phase
            current_cfg_scale = late_cfg_scale

        # Run model prediction with phase-specific CFG
        t_vec = torch.full((img.shape[0],), t_curr, dtype=img.dtype, device=img.device)

        # Text-only and multimodal inputs can have different token counts.
        conditional_ids = txt_ids.new_zeros((img.shape[0], mllm_conditional.shape[1], 3))
        unconditional_ids = txt_ids.new_zeros((img.shape[0], mllm_unconditional.shape[1], 3))

        # Apply PHASE-SPECIFIC CFG if scale is not 1.0
        if current_cfg_scale == 1.0:
            # No CFG, standard prediction with conditional inputs
            pred = model(
                img=img,
                img_ids=img_ids,
                ref_img=vae_conditional,
                ref_img_ids=vae_ids,
                txt=mllm_conditional,
                txt_ids=conditional_ids,
                y=vec,
                timesteps=t_vec,
                guidance=guidance_vec
            )
        elif current_cfg_scale == 0.0:
            # CFG scale 0.0, use only unconditional inputs
            pred = model(
                img=img,
                img_ids=img_ids,
                ref_img=vae_unconditional,
                ref_img_ids=vae_ids,
                txt=mllm_unconditional,
                txt_ids=unconditional_ids,
                y=vec,
                timesteps=t_vec,
                guidance=guidance_vec
            )
        else:
            # Phase-specific CFG with custom scale
            # Conditional forward pass (both MLLM and VAE conditional)
            pred_conditional = model(
                img=img,
                img_ids=img_ids,
                ref_img=vae_conditional,
                ref_img_ids=vae_ids,
                txt=mllm_conditional,
                txt_ids=conditional_ids,
                y=vec,
                timesteps=t_vec,
                guidance=guidance_vec
            )

            # Unconditional forward pass (both MLLM and VAE unconditional)
            pred_unconditional = model(
                img=img,
                img_ids=img_ids,
                ref_img=vae_unconditional,
                ref_img_ids=vae_ids,
                txt=mllm_unconditional,
                txt_ids=unconditional_ids,
                y=vec,
                timesteps=t_vec,
                guidance=guidance_vec
            )

            # Apply phase-specific CFG: unconditional + cfg_scale * (conditional - unconditional)
            pred = pred_unconditional + current_cfg_scale * (pred_conditional - pred_unconditional)

            # Log phase-specific CFG effect periodically
            if i % 10 == 0:
                cond_norm = torch.norm(pred_conditional).item()
                uncond_norm = torch.norm(pred_unconditional).item()
                diff_norm = torch.norm(pred_conditional - pred_unconditional).item()
                logger.debug(f"Phase {phase} CFG Step {i}: scale={current_cfg_scale:.2f}, cond={cond_norm:.4f}, uncond={uncond_norm:.4f}, diff={diff_norm:.4f}")

        # Update images
        img = img + (t_prev - t_curr) * pred

        i += 1

    # Log phase statistics
    logger.info(f"✅ Timestep-aware denoising complete!")
    logger.info(f"   Phase distribution: early={phase_counts['early']}, middle={phase_counts['middle']}, late={phase_counts['late']}")

    return img

def inference(
    batch: dict,
    model: "Flux", internvl, clip, ae, processor,
    accelerator: Accelerator,
    seed: int = 0,
    pe: Literal["d", "h", "w", "o"] = "d",
    eval_mode: Literal["text+image", "text-only", "image-only", "task-based"] = "task-based",
    # Timestep-aware parameters
    early_cfg_scale: float = 1.0,
    middle_cfg_scale: float = 1.0,
    late_cfg_scale: float = 1.0,
    early_threshold: float = 0.7,
    late_threshold: float = 0.3,
    enable_timestep_awareness: bool = False,
    verbose_timestep_aware: bool = False,
    mllm_only: bool = False,
) -> Image.Image:
    """
    Inference function for generating images from batch data with different evaluation modes.

    Args:
        eval_mode:
            - "text+image": Use both text and image inputs (multimodal)
            - "text-only": Use only text input (text-to-image)
            - "image-only": Use only image input (image-to-image)
            - "task-based": Use task from batch data (T2I or I2I)

    Uses dual conditioning: MLLM features (from InternVL) + VAE-encoded reference images
    for rich semantic understanding combined with low-level visual features.
    """

    ref_imgs = batch["ref_imgs"]  # Padded version for MLLM
    # Stage 1 passes every reference through InternVL and uses the VAE only for decoding.
    ref_imgs_vae = () if mllm_only else batch["ref_imgs_vae"]
    prompt = batch["txt"]
    width, height = 512, 512
    num_steps = 25

    # VAE encoding dimensions
    vae_scale_factor = 8
    patch_size = 2

    x = get_noise(
        1, height, width,
        device=accelerator.device,
        dtype=torch.bfloat16,
        seed=seed + accelerator.process_index
    )

    logger.info(f"DEBUG: Generated noise with seed={seed + accelerator.process_index}, eval_mode={eval_mode}")
    logger.info(f"DEBUG: Noise tensor stats - mean={x.mean().item():.6f}, std={x.std().item():.6f}")

    # Calculate sequence length for scheduler (following training loop pattern)
    latent_h, latent_w = height // vae_scale_factor, width // vae_scale_factor
    image_seq_len = (latent_h // patch_size) * (latent_w // patch_size)

    timesteps = get_schedule(
        num_steps,
        image_seq_len,
        shift=True,
    )


    with torch.no_grad():
        # VAE encode reference images for dual conditioning (MLLM features + VAE latents)
        # MULTI-SUBJECT SUPPORT: Handle multiple reference images per sample
        ref_imgs_encoded = []
        ref_imgs_pil = []

        if eval_mode in ["text+image", "image-only"]:
            # Process MLLM reference images (padded version) for PIL conversion
            # ref_imgs is a list where each element is a batched tensor for one reference image position
            # e.g., [first_ref_tensor, second_ref_tensor, ...]
            # We're doing inference with batch_size=1, so we take the first element [0]

            sample_refs_pil = []  # List to hold PIL images for InternVL

            for ref_img in ref_imgs:  # ref_img is a batched tensor (batch_size, channels, height, width)
                # Convert first image in batch to PIL for InternVL processing
                ref_img_pil = transforms.ToPILImage()(ref_img[0].cpu().add(1).div(2).clamp(0, 1))
                sample_refs_pil.append(ref_img_pil)

            # For inference, we need list of lists format to match training
            # Since batch_size=1 in inference, we wrap in another list
            ref_imgs_pil = [sample_refs_pil]  # Now it's [[img1, img2, ...]]

            # Process VAE reference images (bucketed version) for VAE encoding
            # ref_imgs_vae is a list where each element is a batched tensor for one reference image position
            for ref_img_vae in ref_imgs_vae:  # ref_img_vae is a batched tensor (batch_size, channels, height, width)
                # VAE encode this reference image
                ref_img_encoded = ae.encode(ref_img_vae.to(accelerator.device, torch.float32)).to(torch.bfloat16)
                ref_imgs_encoded.append(ref_img_encoded)

            logger.debug(f"Inference: Encoded {len(ref_imgs_encoded)} reference images with VAE")
            logger.debug(f"Inference: Converted {len(sample_refs_pil)} reference images to PIL format")

        # Prepare evaluation mode
        batch_size = len(prompt)
        # FluxPairedDatasetV2 doesn't provide task information, so we determine behavior based on eval_mode
        tasks = None  # No task-based processing needed

        # Flatten ref_imgs_pil for single sample inference (batch_size=1)
        # prepare_internvl_inputs expects List[List[PIL.Image]] but for single sample we can pass List[PIL.Image]
        if ref_imgs_pil and len(ref_imgs_pil) == 1:
            ref_imgs_pil_flat = ref_imgs_pil[0]  # Extract the list of images for the single sample
        else:
            ref_imgs_pil_flat = ref_imgs_pil

        # CORRECT: Use InternVL3 with official HuggingFace template for multimodal encoding
        internvl_inputs = prepare_internvl_inputs(
            processor,
            prompt,
            [ref_imgs_pil_flat] if ref_imgs_pil_flat else None,  # Wrap back in list for batch processing
            max_length=512,
            tasks=tasks,
            eval_mode=eval_mode,
            device=accelerator.device
        )

        # Get InternVL multimodal embeddings using official template approach
        with torch.no_grad():
            outputs = internvl(**internvl_inputs, output_hidden_states=True)

            # DUAL LAYERWISE ATTENTION POOLING: Process text and image tokens separately
            # This leverages specialized processing for different token types
            all_hidden_states = outputs.hidden_states  # All layers
        text_embeddings = process_all_hidden_states_with_dual_layerwise_pooling(
            model, all_hidden_states, internvl_inputs['input_ids'], processor, accelerator.device
        )

        # Add debugging to check embeddings
        embedding_stats = {
            "shape": text_embeddings.shape,
            "mean": text_embeddings.mean().item(),
            "std": text_embeddings.std().item(),
            "norm": text_embeddings.norm().item()
        }
        logger.debug(f"InternVL embeddings stats (multimodal processing): {embedding_stats}")

        # Get CLIP embeddings for compatibility - use appropriate text based on eval_mode
        clip_prompt = prompt
        if eval_mode == "image-only":
            # For image-only mode, use template text for CLIP as well to avoid text leakage
            clip_prompt = ["Reconstruct the image:"] * len(prompt)

        clip_embeddings = clip(clip_prompt)

        # Prepare position IDs exactly like training loop
        bs = x.shape[0]
        latent_h, latent_w = height // vae_scale_factor, width // vae_scale_factor  # VAE encoded dimensions
        patch_h, patch_w = latent_h // patch_size, latent_w // patch_size  # Patch dimensions

        # Image position IDs (following training loop exactly)
        img_ids = torch.zeros(patch_h, patch_w, 3, device=accelerator.device)
        img_ids[..., 1] = img_ids[..., 1] + torch.arange(patch_h, device=accelerator.device)[:, None]
        img_ids[..., 2] = img_ids[..., 2] + torch.arange(patch_w, device=accelerator.device)[None, :]
        img_ids = repeat(img_ids, "h w c -> b (h w) c", b=bs)

        # Reference image processing and position IDs (following training loop logic exactly)
        ref_img_ids_list = []
        ref_imgs_processed = []  # Store processed 3D reference images
        pe_shift_h, pe_shift_w = patch_h, patch_w  # Start after main image (following training loop)

        for ref_img_encoded in ref_imgs_encoded:
            # Get 4D dimensions before converting to 3D (following training loop)
            _, _, ref_latent_h, ref_latent_w = ref_img_encoded.shape

            # Convert to 3D sequence format (following training loop)
            ref_img_3d = rearrange(ref_img_encoded, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch_size, pw=patch_size)
            if ref_img_3d.shape[0] == 1 and bs > 1:
                ref_img_3d = repeat(ref_img_3d, "1 ... -> bs ...", bs=bs)
            ref_imgs_processed.append(ref_img_3d)

            # Create position IDs using 4D dimensions (following training loop)
            ref_patch_h, ref_patch_w = ref_latent_h // patch_size, ref_latent_w // patch_size
            ref_img_ids1 = torch.zeros(ref_patch_h, ref_patch_w, 3, device=accelerator.device)
            h_offset = pe_shift_h if pe in {'d', 'h'} else 0
            w_offset = pe_shift_w if pe in {'d', 'w'} else 0
            ref_img_ids1[..., 1] = ref_img_ids1[..., 1] + torch.arange(ref_patch_h, device=accelerator.device)[:, None] + h_offset
            ref_img_ids1[..., 2] = ref_img_ids1[..., 2] + torch.arange(ref_patch_w, device=accelerator.device)[None, :] + w_offset
            ref_img_ids1 = repeat(ref_img_ids1, "h w c -> b (h w) c", b=bs)
            ref_img_ids_list.append(ref_img_ids1)

            # Update pe shifts for next reference image
            pe_shift_h += ref_patch_h
            pe_shift_w += ref_patch_w

        # Text position IDs
        txt_seq_len = text_embeddings.shape[1]
        txt_ids = torch.zeros((bs, txt_seq_len, 3), device=accelerator.device)

        # Convert 4D noise tensor to 3D sequence format (following prepare_multi_ip)
        x = rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch_size, pw=patch_size)

        # Create inp_cond structure for dual conditioning (MLLM features + VAE latents)
        # Note: text_embeddings now contains InternVL multimodal embeddings (both image and text)
        # The model will concatenate position IDs internally as: txt_ids + img_ids + ref_img_ids
        inp_cond = {
            'img': x,
            'img_ids': img_ids,
            'txt': text_embeddings,
            'txt_ids': txt_ids,
            'vec': clip_embeddings
        }

        # Add VAE reference images if available (dual conditioning)
        if len(ref_imgs_processed) > 0:
            inp_cond['ref_img'] = tuple(ref_imgs_processed)
            inp_cond['ref_img_ids'] = ref_img_ids_list

        logger.info(f"DEBUG: Before denoise - eval_mode={eval_mode}, seed={seed}")
        logger.info(f"DEBUG: text_embeddings stats - shape={text_embeddings.shape}, mean={text_embeddings.mean().item():.6f}, std={text_embeddings.std().item():.6f}")
        logger.info(f"DEBUG: clip_embeddings stats - shape={clip_embeddings.shape}, mean={clip_embeddings.mean().item():.6f}, std={clip_embeddings.std().item():.6f}")
        if 'ref_img' in inp_cond:
            logger.info(f"DEBUG: Using dual conditioning - MLLM features + {len(ref_imgs_processed)} VAE reference images")

        # Prepare unconditional reference images for CFG (zeros)
        ref_img_unconditional = None
        if 'ref_img' in inp_cond and enable_timestep_awareness:
            ref_img_unconditional = tuple([torch.zeros_like(ref) for ref in inp_cond['ref_img']])
            logger.info(f"DEBUG: Created {len(ref_img_unconditional)} unconditional reference images for timestep-aware CFG")

        # Use timestep-aware denoising or standard denoising
        if enable_timestep_awareness:
            logger.info(f"🎯 Using TIMESTEP-AWARE denoising with phase-specific CFG")
            logger.info(f"   Early CFG: {early_cfg_scale}, Middle CFG: {middle_cfg_scale}, Late CFG: {late_cfg_scale}")
            x = denoise_timestep_aware(
                model,
                img=inp_cond['img'],
                img_ids=inp_cond['img_ids'],
                txt=inp_cond['txt'],
                txt_ids=inp_cond['txt_ids'],
                vec=inp_cond['vec'],
                timesteps=timesteps,
                guidance=4,
                ref_img=inp_cond.get('ref_img', None),
                ref_img_ids=inp_cond.get('ref_img_ids', None),
                ref_img_unconditional=ref_img_unconditional,
                early_cfg_scale=early_cfg_scale,
                middle_cfg_scale=middle_cfg_scale,
                late_cfg_scale=late_cfg_scale,
                processor=processor,
                internvl=internvl,
                prompts=prompt,
                device=accelerator.device,
                early_threshold=early_threshold,
                late_threshold=late_threshold,
                enable_timestep_awareness=True,
                verbose=verbose_timestep_aware,
            )
        else:
            logger.info(f"📝 Using STANDARD denoising")
            x = denoise(
                model,
                **inp_cond,
                timesteps=timesteps,
                guidance=4,
            )

        x = unpack(x.float(), height, width)
        x = ae.decode(x)

    x1 = x.clamp(-1, 1)
    x1 = rearrange(x1[-1], "c h w -> h w c")
    output_img = Image.fromarray((127.5 * (x1 + 1.0)).cpu().byte().numpy())

    return output_img
