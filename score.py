#!/usr/bin/env python3
"""
DreamBench Evaluation Script for DINO-I, CLIP-I, and CLIP-T metrics
Calculates similarity metrics between generated images and reference images/prompts
"""

import argparse
import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import logging
from typing import Dict, List, Any
from dataclasses import dataclass

# Model imports
import clip
from transformers import AutoImageProcessor, ViTModel
from torchvision import transforms

# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

@dataclass
class EvaluationConfig:
    """Configuration for evaluation"""
    results_json: str
    dataset_base_path: str
    output_dir: str
    device: str = "cuda"
    batch_size: int = 512
    clip_model: str = "ViT-B/32"
    dino_model: str = "facebook/dino-vits16"
    image_size: int = 224

class ImageProcessor:
    """Handle image loading and preprocessing"""

    def __init__(self, image_size: int = 224):
        self.image_size = image_size
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def load_and_process_image(self, image_path: str) -> torch.Tensor:
        """Load and preprocess a single image"""
        try:
            image = Image.open(image_path).convert('RGB')
            return self.transform(image)
        except Exception as e:
            raise ValueError(f"Cannot decode {image_path}") from e

    def process_batch(self, image_paths: List[str]) -> torch.Tensor:
        """Process a batch of images"""
        images = []
        for path in image_paths:
            img = self.load_and_process_image(path)
            images.append(img)
        return torch.stack(images)

class DINOEvaluator:
    """DINO-based image similarity evaluator"""

    def __init__(self, model_name: str = "facebook/dino-vits16", device: str = "cuda"):
        self.device = device
        logger.info(f"Loading DINO model: {model_name}")

        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = ViTModel.from_pretrained(model_name).to(device)
        self.model.eval()

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract DINO features from images"""
        with torch.no_grad():
            # DINO expects specific preprocessing
            images = images.to(self.device)

            # Convert to PIL for processor
            pil_images = []
            for img in images:
                # Denormalize and convert to PIL
                img_denorm = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(img.device)
                img_denorm = img_denorm + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(img.device)
                img_denorm = torch.clamp(img_denorm, 0, 1)
                img_pil = transforms.ToPILImage()(img_denorm.cpu())
                pil_images.append(img_pil)

            # Process with DINO processor
            inputs = self.processor(images=pil_images, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)

            # Use CLS token features
            features = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]

            # Normalize features
            features = F.normalize(features, p=2, dim=1)

        return features

    def compute_similarity(self, features1: torch.Tensor, features2: torch.Tensor) -> torch.Tensor:
        """Compute cosine similarity between features"""
        return F.cosine_similarity(features1, features2, dim=1)

class CLIPEvaluator:
    """CLIP-based image and text similarity evaluator"""

    def __init__(self, model_name: str = "ViT-B/32", device: str = "cuda"):
        self.device = device
        logger.info(f"Loading CLIP model: {model_name}")

        self.model, self.preprocess = clip.load(model_name, device=device)
        self.model.eval()

    def extract_image_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract CLIP image features"""
        with torch.no_grad():
            # CLIP expects specific preprocessing
            images = images.to(self.device)

            # Convert to CLIP format
            clip_images = []
            for img in images:
                # Denormalize
                img_denorm = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(img.device)
                img_denorm = img_denorm + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(img.device)
                img_denorm = torch.clamp(img_denorm, 0, 1)

                # Apply CLIP preprocessing
                img_pil = transforms.ToPILImage()(img_denorm.cpu())
                clip_img = self.preprocess(img_pil).unsqueeze(0)
                clip_images.append(clip_img)

            clip_batch = torch.cat(clip_images, dim=0).to(self.device)

            # Extract features
            features = self.model.encode_image(clip_batch)
            features = F.normalize(features, p=2, dim=1)

        return features

    def extract_text_features(self, texts: List[str]) -> torch.Tensor:
        """Extract CLIP text features"""
        with torch.no_grad():
            # Tokenize texts
            text_inputs = clip.tokenize(texts).to(self.device)

            # Extract features
            features = self.model.encode_text(text_inputs)
            features = F.normalize(features, p=2, dim=1)

        return features

    def compute_similarity(self, features1: torch.Tensor, features2: torch.Tensor) -> torch.Tensor:
        """Compute cosine similarity between features"""
        return F.cosine_similarity(features1, features2, dim=1)

class DreamBenchEvaluator:
    """Main evaluator for DreamBench metrics"""

    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Initialize components
        self.image_processor = ImageProcessor(config.image_size)
        self.dino_evaluator = DINOEvaluator(config.dino_model, self.device)
        self.clip_evaluator = CLIPEvaluator(config.clip_model, self.device)

        # Create output directory
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    def load_evaluation_data(self) -> List[Dict[str, Any]]:
        """Load evaluation data from results JSON"""
        logger.info(f"Loading evaluation data from: {self.config.results_json}")

        with open(self.config.results_json, 'r') as f:
            data = json.load(f)

        # Filter successful results
        successful_results = [item for item in data if item.get('success', False)]
        logger.info(f"Loaded {len(successful_results)} successful results out of {len(data)} total")

        if len(successful_results) != len(data):
            raise ValueError("Manifest contains failed generations")
        return successful_results

    def resolve_image_paths(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Resolve and validate image paths"""
        resolved_data = []

        for item in data:
            # Resolve reference image path
            ref_path = item['image_path']
            if not os.path.isabs(ref_path):
                ref_path = os.path.join(self.config.dataset_base_path, ref_path)

            # Resolve generated image path
            gen_path = item['output_path']
            if not os.path.isabs(gen_path):
                gen_path = os.path.join(os.getcwd(), gen_path)

            # Check if files exist
            if not os.path.exists(ref_path):
                logger.warning(f"Reference image not found: {ref_path}")
                continue

            if not os.path.exists(gen_path):
                logger.warning(f"Generated image not found: {gen_path}")
                continue

            resolved_item = item.copy()
            resolved_item['reference_image_path'] = ref_path
            resolved_item['generated_image_path'] = gen_path
            resolved_data.append(resolved_item)

        logger.info(f"Resolved {len(resolved_data)} valid image pairs")
        if len(resolved_data) != len(data):
            raise FileNotFoundError("Missing images in the scoring manifest")
        return resolved_data

    def evaluate_batch(self, batch_data: List[Dict[str, Any]]) -> Dict[str, List[float]]:
        """Evaluate a batch of images"""

        # Extract paths and prompts
        ref_paths = [item['reference_image_path'] for item in batch_data]
        gen_paths = [item['generated_image_path'] for item in batch_data]
        prompts = [item['prompt'] for item in batch_data]

        # Load and process images
        ref_images = self.image_processor.process_batch(ref_paths)
        gen_images = self.image_processor.process_batch(gen_paths)

        # Extract DINO features
        ref_dino_features = self.dino_evaluator.extract_features(ref_images)
        gen_dino_features = self.dino_evaluator.extract_features(gen_images)

        # Extract CLIP features
        ref_clip_features = self.clip_evaluator.extract_image_features(ref_images)
        gen_clip_features = self.clip_evaluator.extract_image_features(gen_images)
        text_clip_features = self.clip_evaluator.extract_text_features(prompts)

        # Compute similarities
        dino_i_scores = self.dino_evaluator.compute_similarity(gen_dino_features, ref_dino_features)
        clip_i_scores = self.clip_evaluator.compute_similarity(gen_clip_features, ref_clip_features)
        clip_t_scores = self.clip_evaluator.compute_similarity(gen_clip_features, text_clip_features)

        return {
            'dino_i': dino_i_scores.cpu().numpy().tolist(),
            'clip_i': clip_i_scores.cpu().numpy().tolist(),
            'clip_t': clip_t_scores.cpu().numpy().tolist()
        }

    def run_evaluation(self) -> Dict[str, Any]:
        """Run full evaluation"""
        logger.info("Starting DreamBench evaluation...")

        # Load and prepare data
        data = self.load_evaluation_data()
        data = self.resolve_image_paths(data)

        if not data:
            raise ValueError("No valid data found for evaluation")

        # Initialize results
        all_results = {
            'dino_i': [],
            'clip_i': [],
            'clip_t': [],
            'metadata': []
        }

        # Process in batches
        num_batches = (len(data) + self.config.batch_size - 1) // self.config.batch_size

        for i in tqdm(range(num_batches), desc="Evaluating batches"):
            start_idx = i * self.config.batch_size
            end_idx = min((i + 1) * self.config.batch_size, len(data))
            batch_data = data[start_idx:end_idx]

            try:
                batch_results = self.evaluate_batch(batch_data)

                # Accumulate results
                all_results['dino_i'].extend(batch_results['dino_i'])
                all_results['clip_i'].extend(batch_results['clip_i'])
                all_results['clip_t'].extend(batch_results['clip_t'])

                # Store metadata
                for j, item in enumerate(batch_data):
                    all_results['metadata'].append({
                        'index': item['index'],
                        'prompt': item['prompt'],
                        'reference_image_path': item['reference_image_path'],
                        'generated_image_path': item['generated_image_path'],
                        'dino_i': batch_results['dino_i'][j],
                        'clip_i': batch_results['clip_i'][j],
                        'clip_t': batch_results['clip_t'][j]
                    })

            except Exception as e:
                raise RuntimeError(f"Error processing batch {i}") from e

        # Compute statistics
        stats = self.compute_statistics(all_results)

        # Save results
        self.save_results(all_results, stats)

        logger.info("Evaluation completed successfully!")
        return stats

    def compute_statistics(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Compute evaluation statistics"""
        stats = {
            'total_samples': len(results['dino_i']),
            'dino_i': {
                'mean': np.mean(results['dino_i']),
                'std': np.std(results['dino_i']),
                'min': np.min(results['dino_i']),
                'max': np.max(results['dino_i']),
                'median': np.median(results['dino_i'])
            },
            'clip_i': {
                'mean': np.mean(results['clip_i']),
                'std': np.std(results['clip_i']),
                'min': np.min(results['clip_i']),
                'max': np.max(results['clip_i']),
                'median': np.median(results['clip_i'])
            },
            'clip_t': {
                'mean': np.mean(results['clip_t']),
                'std': np.std(results['clip_t']),
                'min': np.min(results['clip_t']),
                'max': np.max(results['clip_t']),
                'median': np.median(results['clip_t'])
            }
        }

        return stats

    def save_results(self, results: Dict[str, Any], stats: Dict[str, Any]):
        """Save evaluation results"""
        # Save detailed results
        detailed_results_path = os.path.join(self.config.output_dir, "detailed_results.json")
        with open(detailed_results_path, 'w') as f:
            json.dump(results, f, indent=2)

        # Save statistics
        stats_path = os.path.join(self.config.output_dir, "evaluation_stats.json")
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        # Save summary
        summary_path = os.path.join(self.config.output_dir, "evaluation_summary.txt")
        with open(summary_path, 'w') as f:
            f.write("DreamBench Evaluation Results\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Total Samples: {stats['total_samples']}\n\n")

            f.write("DINO-I (Image Similarity):\n")
            f.write(f"  Mean: {stats['dino_i']['mean']:.4f} ± {stats['dino_i']['std']:.4f}\n")
            f.write(f"  Median: {stats['dino_i']['median']:.4f}\n")
            f.write(f"  Range: [{stats['dino_i']['min']:.4f}, {stats['dino_i']['max']:.4f}]\n\n")

            f.write("CLIP-I (Image Similarity):\n")
            f.write(f"  Mean: {stats['clip_i']['mean']:.4f} ± {stats['clip_i']['std']:.4f}\n")
            f.write(f"  Median: {stats['clip_i']['median']:.4f}\n")
            f.write(f"  Range: [{stats['clip_i']['min']:.4f}, {stats['clip_i']['max']:.4f}]\n\n")

            f.write("CLIP-T (Text-Image Similarity):\n")
            f.write(f"  Mean: {stats['clip_t']['mean']:.4f} ± {stats['clip_t']['std']:.4f}\n")
            f.write(f"  Median: {stats['clip_t']['median']:.4f}\n")
            f.write(f"  Range: [{stats['clip_t']['min']:.4f}, {stats['clip_t']['max']:.4f}]\n\n")

        logger.info(f"Results saved to: {self.config.output_dir}")
        logger.info(f"Summary statistics:")
        logger.info(f"  DINO-I: {stats['dino_i']['mean']:.4f} ± {stats['dino_i']['std']:.4f}")
        logger.info(f"  CLIP-I: {stats['clip_i']['mean']:.4f} ± {stats['clip_i']['std']:.4f}")
        logger.info(f"  CLIP-T: {stats['clip_t']['mean']:.4f} ± {stats['clip_t']['std']:.4f}")

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="DreamBench Evaluation for DINO-I, CLIP-I, and CLIP-T metrics")

    parser.add_argument(
        "--results_json",
        type=str,
        required=True,
        help="Path to the results JSON file from batch inference"
    )

    parser.add_argument(
        "--dataset_base_path",
        type=str,
        required=True,
        help="Base path for the dataset (where reference images are located)"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./evaluation_results",
        help="Directory to save evaluation results"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use for computation"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=512,
        help="Batch size for evaluation"
    )

    parser.add_argument(
        "--clip_model",
        type=str,
        default="ViT-B/32",
        choices=["ViT-B/32", "ViT-B/16", "ViT-L/14"],
        help="CLIP model to use"
    )

    parser.add_argument(
        "--dino_model",
        type=str,
        default="facebook/dino-vits16",
        help="DINO model to use"
    )

    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Image size for evaluation"
    )

    return parser.parse_args()

def main():
    """Main execution function"""
    args = parse_args()

    # Create configuration
    config = EvaluationConfig(
        results_json=args.results_json,
        dataset_base_path=args.dataset_base_path,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
        clip_model=args.clip_model,
        dino_model=args.dino_model,
        image_size=args.image_size
    )

    # Run evaluation
    evaluator = DreamBenchEvaluator(config)
    stats = evaluator.run_evaluation()

    print("\n" + "="*50)
    print("EVALUATION COMPLETED")
    print("="*50)
    print(f"Total Samples: {stats['total_samples']}")
    print(f"DINO-I: {stats['dino_i']['mean']:.4f} ± {stats['dino_i']['std']:.4f}")
    print(f"CLIP-I: {stats['clip_i']['mean']:.4f} ± {stats['clip_i']['std']:.4f}")
    print(f"CLIP-T: {stats['clip_t']['mean']:.4f} ± {stats['clip_t']['std']:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()
