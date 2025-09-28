#!/usr/bin/env python3
"""
Evaluation and Metrics for Capsule Defect GAN
Implements FID, IS, LPIPS, and other quality metrics
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torchvision.models import inception_v3
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import classification_report, confusion_matrix
import lpips
from tqdm import tqdm
import os
from pathlib import Path
import json

class GANEvaluator:
    """Comprehensive evaluation suite for GAN-generated images"""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
        # Initialize metrics
        self.inception_model = None
        self.lpips_model = None
        
        # Results storage
        self.metrics_history = []
        
    def load_inception_model(self):
        """Load InceptionV3 model for FID and IS calculation"""
        if self.inception_model is None:
            self.inception_model = inception_v3(pretrained=True, transform_input=False)
            self.inception_model.fc = nn.Identity()  # Remove final layer
            self.inception_model.eval().to(self.device)
        return self.inception_model
    
    def load_lpips_model(self):
        """Load LPIPS model for perceptual similarity"""
        if self.lpips_model is None:
            self.lpips_model = lpips.LPIPS(net='alex').to(self.device)
        return self.lpips_model
    
    def preprocess_images(self, images, target_size=299):
        """Preprocess images for inception model"""
        if isinstance(images, torch.Tensor):
            images = images.clone()
        else:
            images = torch.tensor(images)
        
        # Ensure proper range [0, 1]
        if images.max() > 1.0:
            images = images / 255.0
        
        # Resize to inception input size
        if images.shape[-1] != target_size:
            images = F.interpolate(images, size=(target_size, target_size), 
                                 mode='bilinear', align_corners=False)
        
        # Normalize for inception
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                       std=[0.229, 0.224, 0.225])
        
        normalized_images = torch.stack([normalize(img) for img in images])
        return normalized_images
    
    def get_inception_features(self, images, batch_size=50):
        """Extract features using InceptionV3"""
        model = self.load_inception_model()
        
        # Preprocess images
        images = self.preprocess_images(images)
        
        features = []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i:i+batch_size].to(self.device)
                feat = model(batch)
                features.append(feat.cpu().numpy())
        
        return np.concatenate(features, axis=0)
    
    def calculate_fid(self, real_images, fake_images, batch_size=50):
        """Calculate Fréchet Inception Distance"""
        print("Calculating FID...")
        
        # Get inception features
        real_features = self.get_inception_features(real_images, batch_size)
        fake_features = self.get_inception_features(fake_images, batch_size)
        
        # Calculate statistics
        mu_real = np.mean(real_features, axis=0)
        sigma_real = np.cov(real_features, rowvar=False)
        
        mu_fake = np.mean(fake_features, axis=0)
        sigma_fake = np.cov(fake_features, rowvar=False)
        
        # Calculate FID
        diff = mu_real - mu_fake
        covmean = self._calculate_covmean(sigma_real, sigma_fake)
        
        fid = diff.dot(diff) + np.trace(sigma_real + sigma_fake - 2 * covmean)
        return float(fid)
    
    def _calculate_covmean(self, sigma1, sigma2, eps=1e-6):
        """Calculate the geometric mean of two covariance matrices"""
        from scipy import linalg
        
        # Add small epsilon to diagonal for numerical stability
        sigma1 = sigma1 + eps * np.eye(sigma1.shape[0])
        sigma2 = sigma2 + eps * np.eye(sigma2.shape[0])
        
        # Calculate sqrt of product
        product = sigma1.dot(sigma2)
        covmean, _ = linalg.sqrtm(product, disp=False)
        
        # Handle numerical issues
        if not np.isfinite(covmean).all():
            print("Warning: Non-finite values in covmean, using approximation")
            covmean = linalg.sqrtm(product.real)
        
        return covmean.real
    
    def calculate_inception_score(self, images, batch_size=50, splits=10):
        """Calculate Inception Score"""
        print("Calculating Inception Score...")
        
        model = self.load_inception_model()
        # Load full inception model with classifier
        full_model = inception_v3(pretrained=True).eval().to(self.device)
        
        images = self.preprocess_images(images)
        
        # Get predictions
        predictions = []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i:i+batch_size].to(self.device)
                pred = F.softmax(full_model(batch), dim=1)
                predictions.append(pred.cpu().numpy())
        
        predictions = np.concatenate(predictions, axis=0)
        
        # Calculate IS for each split
        scores = []
        for i in range(splits):
            part = predictions[i * (len(predictions) // splits): 
                            (i + 1) * (len(predictions) // splits)]
            
            # Calculate KL divergence
            py = np.mean(part, axis=0)
            kl_divs = []
            for j in range(part.shape[0]):
                kl_div = np.sum(part[j] * np.log(part[j] / py + 1e-10))
                kl_divs.append(kl_div)
            
            scores.append(np.exp(np.mean(kl_divs)))
        
        return np.mean(scores), np.std(scores)
    
    def calculate_lpips_score(self, real_images, fake_images, batch_size=25):
        """Calculate LPIPS (Learned Perceptual Image Patch Similarity)"""
        print("Calculating LPIPS...")
        
        model = self.load_lpips_model()
        
        # Ensure images are in correct format
        if isinstance(real_images, torch.Tensor):
            real_images = real_images.clone()
        if isinstance(fake_images, torch.Tensor):
            fake_images = fake_images.clone()
        
        # Normalize to [-1, 1] for LPIPS
        real_images = (real_images * 2) - 1
        fake_images = (fake_images * 2) - 1
        
        distances = []
        min_samples = min(len(real_images), len(fake_images))
        
        with torch.no_grad():
            for i in range(0, min_samples, batch_size):
                end_idx = min(i + batch_size, min_samples)
                real_batch = real_images[i:end_idx].to(self.device)
                fake_batch = fake_images[i:end_idx].to(self.device)
                
                dist = model(real_batch, fake_batch)
                distances.append(dist.cpu().numpy())
        
        distances = np.concatenate(distances, axis=0)
        return float(np.mean(distances)), float(np.std(distances))
    
    def calculate_ssim_score(self, real_images, fake_images):
        """Calculate Structural Similarity Index"""
        print("Calculating SSIM...")
        
        # Convert tensors to numpy if needed
        if isinstance(real_images, torch.Tensor):
            real_images = real_images.cpu().numpy()
        if isinstance(fake_images, torch.Tensor):
            fake_images = fake_images.cpu().numpy()
        
        # Ensure correct format (B, C, H, W) -> (B, H, W, C)
        if real_images.shape[1] == 3:  # Channel first
            real_images = np.transpose(real_images, (0, 2, 3, 1))
        if fake_images.shape[1] == 3:  # Channel first
            fake_images = np.transpose(fake_images, (0, 2, 3, 1))
        
        ssim_scores = []
        min_samples = min(len(real_images), len(fake_images))
        
        for i in range(min_samples):
            real_img = real_images[i]
            fake_img = fake_images[i]
            
            # Convert to grayscale for SSIM if needed
            if len(real_img.shape) == 3:
                real_gray = cv2.cvtColor(real_img.astype(np.float32), cv2.COLOR_RGB2GRAY)
                fake_gray = cv2.cvtColor(fake_img.astype(np.float32), cv2.COLOR_RGB2GRAY)
            else:
                real_gray = real_img.astype(np.float32)
                fake_gray = fake_img.astype(np.float32)
            
            score = ssim(real_gray, fake_gray, data_range=1.0)
            ssim_scores.append(score)
        
        return np.mean(ssim_scores), np.std(ssim_scores)
    
    def evaluate_diversity(self, generated_images, num_pairs=1000):
        """Evaluate diversity of generated images using pairwise LPIPS"""
        print("Evaluating diversity...")
        
        model = self.load_lpips_model()
        
        # Randomly sample pairs
        n_images = len(generated_images)
        pairs = np.random.choice(n_images, size=(num_pairs, 2), replace=True)
        
        distances = []
        
        with torch.no_grad():
            for i, (idx1, idx2) in enumerate(pairs):
                if i % 100 == 0:
                    print(f"Processing pair {i}/{num_pairs}")
                
                img1 = generated_images[idx1:idx1+1].to(self.device)
                img2 = generated_images[idx2:idx2+1].to(self.device)
                
                # Normalize to [-1, 1]
                img1 = (img1 * 2) - 1
                img2 = (img2 * 2) - 1
                
                dist = model(img1, img2)
                distances.append(float(dist.cpu().numpy()))
        
        return np.mean(distances), np.std(distances)
    
    def evaluate_classifier_performance(self, real_images, real_labels, 
                                      fake_images, fake_labels, num_epochs=50):
        """Evaluate how well a classifier can distinguish real vs fake images"""
        print("Training classifier for real/fake detection...")
        
        # Simple CNN classifier
        class SimpleClassifier(nn.Module):
            def __init__(self, num_classes):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 64, 3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(64, 128, 3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(128, 256, 3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d(1)
                )
                self.classifier = nn.Linear(256, num_classes)
            
            def forward(self, x):
                x = self.features(x)
                x = x.view(x.size(0), -1)
                return self.classifier(x)
        
        # Prepare data
        all_images = torch.cat([real_images, fake_images], dim=0)
        all_labels = torch.cat([real_labels, fake_labels], dim=0)
        
        # Create binary labels (0: real, 1: fake)
        binary_labels = torch.cat([
            torch.zeros(len(real_images)),
            torch.ones(len(fake_images))
        ]).long()
        
        # Create dataset
        dataset = torch.utils.data.TensorDataset(all_images, binary_labels)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
        
        # Initialize classifier
        classifier = SimpleClassifier(2).to(self.device)
        optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        classifier.train()
        for epoch in range(num_epochs):
            total_loss = 0
            correct = 0
            total = 0
            
            for images, labels in dataloader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = classifier(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Loss {total_loss/len(dataloader):.4f}, "
                      f"Acc {100.*correct/total:.2f}%")
        
        final_accuracy = 100. * correct / total
        return final_accuracy
    
    def evaluate_defect_consistency(self, generator, num_samples_per_defect=100):
        """Evaluate consistency of defect generation"""
        print("Evaluating defect consistency...")
        
        generator.eval()
        consistency_scores = {}
        
        for defect_type in range(generator.num_classes):
            # Generate multiple samples of the same defect type
            with torch.no_grad():
                z = torch.randn(num_samples_per_defect, generator.latent_dim).to(self.device)
                labels = torch.full((num_samples_per_defect,), defect_type).to(self.device)
                generated = generator(z, labels)
            
            # Calculate pairwise similarities
            model = self.load_lpips_model()
            similarities = []
            
            for i in range(min(50, num_samples_per_defect)):  # Limit for efficiency
                for j in range(i+1, min(50, num_samples_per_defect)):
                    img1 = (generated[i:i+1] * 2) - 1  # Normalize to [-1, 1]
                    img2 = (generated[j:j+1] * 2) - 1
                    
                    with torch.no_grad():
                        sim = 1 - model(img1, img2).item()  # Convert distance to similarity
                    similarities.append(sim)
            
            consistency_scores[defect_type] = np.mean(similarities)
        
        return consistency_scores
    
    def comprehensive_evaluation(self, generator, real_dataloader, num_generated=1000):
        """Perform comprehensive evaluation of the GAN"""
        print("Starting comprehensive evaluation...")
        
        # Generate samples
        print(f"Generating {num_generated} samples...")
        generator.eval()
        generated_images = []
        generated_labels = []
        
        batch_size = 50
        with torch.no_grad():
            for i in range(0, num_generated, batch_size):
                current_batch = min(batch_size, num_generated - i)
                z = torch.randn(current_batch, generator.latent_dim).to(self.device)
                labels = torch.randint(0, generator.num_classes, (current_batch,)).to(self.device)
                
                gen_imgs = generator(z, labels)
                generated_images.append(gen_imgs.cpu())
                generated_labels.append(labels.cpu())
        
        generated_images = torch.cat(generated_images, dim=0)
        generated_labels = torch.cat(generated_labels, dim=0)
        
        # Collect real images
        print("Collecting real images...")
        real_images = []
        real_labels = []
        
        for i, (imgs, lbls) in enumerate(real_dataloader):
            real_images.append(imgs)
            real_labels.append(lbls)
            if len(real_images) * imgs.shape[0] >= num_generated:
                break
        
        real_images = torch.cat(real_images, dim=0)[:num_generated]
        real_labels = torch.cat(real_labels, dim=0)[:num_generated]
        
        # Calculate metrics
        results = {}
        
        # FID Score
        try:
            results['fid'] = self.calculate_fid(real_images, generated_images)
        except Exception as e:
            print(f"FID calculation failed: {e}")
            results['fid'] = float('inf')
        
        # Inception Score
        try:
            is_mean, is_std = self.calculate_inception_score(generated_images)
            results['inception_score_mean'] = is_mean
            results['inception_score_std'] = is_std
        except Exception as e:
            print(f"IS calculation failed: {e}")
            results['inception_score_mean'] = 0.0
            results['inception_score_std'] = 0.0
        
        # LPIPS Score
        try:
            lpips_mean, lpips_std = self.calculate_lpips_score(real_images, generated_images)
            results['lpips_mean'] = lpips_mean
            results['lpips_std'] = lpips_std
        except Exception as e:
            print(f"LPIPS calculation failed: {e}")
            results['lpips_mean'] = 1.0
            results['lpips_std'] = 0.0
        
        # SSIM Score
        try:
            ssim_mean, ssim_std = self.calculate_ssim_score(real_images, generated_images)
            results['ssim_mean'] = ssim_mean
            results['ssim_std'] = ssim_std
        except Exception as e:
            print(f"SSIM calculation failed: {e}")
            results['ssim_mean'] = 0.0
            results['ssim_std'] = 0.0
        
        # Diversity Score
        try:
            div_mean, div_std = self.evaluate_diversity(generated_images)
            results['diversity_mean'] = div_mean
            results['diversity_std'] = div_std
        except Exception as e:
            print(f"Diversity calculation failed: {e}")
            results['diversity_mean'] = 0.0
            results['diversity_std'] = 0.0
        
        # Defect Consistency
        try:
            consistency = self.evaluate_defect_consistency(generator)
            results['defect_consistency'] = consistency
        except Exception as e:
            print(f"Consistency calculation failed: {e}")
            results['defect_consistency'] = {}
        
        # Store results
        self.metrics_history.append(results)
        
        return results
    
    def plot_evaluation_results(self, results, save_path="evaluation_results.png"):
        """Plot comprehensive evaluation results"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        # FID Score (lower is better)
        axes[0].bar(['FID'], [results['fid']], color='red' if results['fid'] > 100 else 'green')
        axes[0].set_title('FID Score (Lower is Better)')
        axes[0].set_ylabel('FID')
        
        # Inception Score (higher is better)
        axes[1].bar(['IS'], [results['inception_score_mean']], 
                   yerr=[results['inception_score_std']], color='green')
        axes[1].set_title('Inception Score (Higher is Better)')
        axes[1].set_ylabel('IS')
        
        # LPIPS Score (lower is better)
        axes[2].bar(['LPIPS'], [results['lpips_mean']], 
                   yerr=[results['lpips_std']], 
                   color='red' if results['lpips_mean'] > 0.5 else 'green')
        axes[2].set_title('LPIPS Score (Lower is Better)')
        axes[2].set_ylabel('LPIPS')
        
        # SSIM Score (higher is better)
        axes[3].bar(['SSIM'], [results['ssim_mean']], 
                   yerr=[results['ssim_std']], color='green')
        axes[3].set_title('SSIM Score (Higher is Better)')
        axes[3].set_ylabel('SSIM')
        
        # Diversity Score
        axes[4].bar(['Diversity'], [results['diversity_mean']], 
                   yerr=[results['diversity_std']], color='blue')
        axes[4].set_title('Diversity Score')
        axes[4].set_ylabel('Diversity')
        
        # Defect Consistency
        if results['defect_consistency']:
            defect_types = list(results['defect_consistency'].keys())
            consistency_scores = list(results['defect_consistency'].values())
            axes[5].bar([f'D{i}' for i in defect_types], consistency_scores, color='purple')
            axes[5].set_title('Defect Consistency')
            axes[5].set_ylabel('Consistency Score')
            axes[5].set_xlabel('Defect Type')
        else:
            axes[5].text(0.5, 0.5, 'No Consistency Data', 
                        ha='center', va='center', transform=axes[5].transAxes)
            axes[5].set_title('Defect Consistency')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_evaluation_report(self, results, save_path="evaluation_report.json"):
        """Generate detailed evaluation report"""
        report = {
            'evaluation_summary': {
                'fid_score': results['fid'],
                'inception_score': f"{results['inception_score_mean']:.3f} ± {results['inception_score_std']:.3f}",
                'lpips_score': f"{results['lpips_mean']:.3f} ± {results['lpips_std']:.3f}",
                'ssim_score': f"{results['ssim_mean']:.3f} ± {results['ssim_std']:.3f}",
                'diversity_score': f"{results['diversity_mean']:.3f} ± {results['diversity_std']:.3f}",
                'defect_consistency': results['defect_consistency']
            },
            'quality_assessment': {
                'overall_quality': 'Good' if results['fid'] < 50 else 'Fair' if results['fid'] < 100 else 'Poor',
                'visual_fidelity': 'High' if results['ssim_mean'] > 0.7 else 'Medium' if results['ssim_mean'] > 0.5 else 'Low',
                'diversity': 'High' if results['diversity_mean'] > 0.3 else 'Medium' if results['diversity_mean'] > 0.2 else 'Low'
            },
            'recommendations': self._generate_recommendations(results),
            'detailed_metrics': results
        }
        
        # Save report
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Print summary
        print("\n=== Evaluation Summary ===")
        print(f"FID Score: {results['fid']:.2f}")
        print(f"Inception Score: {results['inception_score_mean']:.3f} ± {results['inception_score_std']:.3f}")
        print(f"LPIPS Score: {results['lpips_mean']:.3f} ± {results['lpips_std']:.3f}")
        print(f"SSIM Score: {results['ssim_mean']:.3f} ± {results['ssim_std']:.3f}")
        print(f"Diversity Score: {results['diversity_mean']:.3f} ± {results['diversity_std']:.3f}")
        print(f"\nOverall Quality: {report['quality_assessment']['overall_quality']}")
        print(f"Report saved to: {save_path}")
        
        return report
    
    def _generate_recommendations(self, results):
        """Generate improvement recommendations based on results"""
        recommendations = []
        
        if results['fid'] > 100:
            recommendations.append("High FID score suggests poor image quality. Consider:\n"
                                  "- Increasing training epochs\n"
                                  "- Adjusting learning rates\n"
                                  "- Using spectral normalization\n"
                                  "- Implementing progressive growing")
        
        if results['inception_score_mean'] < 2.0:
            recommendations.append("Low Inception Score indicates poor diversity/quality. Consider:\n"
                                  "- Balancing generator and discriminator training\n"
                                  "- Using label smoothing\n"
                                  "- Implementing feature matching loss")
        
        if results['diversity_mean'] < 0.2:
            recommendations.append("Low diversity score suggests mode collapse. Consider:\n"
                                  "- Using different GAN variants (WGAN-GP, StyleGAN)\n"
                                  "- Implementing unrolled GANs\n"
                                  "- Using multiple discriminators")
        
        if results['ssim_mean'] < 0.5:
            recommendations.append("Low SSIM suggests structural differences from real images. Consider:\n"
                                  "- Adding perceptual loss\n"
                                  "- Using pre-trained feature extractors\n"
                                  "- Implementing self-attention mechanisms")
        
        if not recommendations:
            recommendations.append("Good performance! Consider fine-tuning for specific defect types or "
                                  "implementing conditional controls for better defect specification.")
        
        return recommendations
    
    def compare_model_versions(self, results_list, model_names, save_path="model_comparison.png"):
        """Compare multiple model versions"""
        metrics = ['fid', 'inception_score_mean', 'lpips_mean', 'ssim_mean', 'diversity_mean']
        metric_names = ['FID', 'Inception Score', 'LPIPS', 'SSIM', 'Diversity']
        
        fig, axes = plt.subplots(1, len(metrics), figsize=(20, 4))
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            values = [results[metric] for results in results_list]
            axes[i].bar(model_names, values)
            axes[i].set_title(name)
            axes[i].set_xlabel('Model')
            axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """Main function for evaluation"""
    print("=== GAN Evaluation Suite ===")
    
    # This would typically be called with trained models and data
    print("This is a comprehensive evaluation suite for GAN models.")
    print("To use:")
    print("1. Train your GAN model using the main training script")
    print("2. Load your trained model and real dataset")
    print("3. Create an evaluator instance: evaluator = GANEvaluator()")
    print("4. Run evaluation: results = evaluator.comprehensive_evaluation(generator, dataloader)")
    print("5. Generate report: evaluator.generate_evaluation_report(results)")
    
    # Example usage (commented out as it requires trained models):
    """
    # Load trained model
    from dcgan_capsule_implementation import CapsuleGAN
    
    gan = CapsuleGAN()
    gan.load_model('models/capsule_gan.pth')
    
    # Load real data
    from data_preparation_script import CapsuleDataset
    dataset = CapsuleDataset('data/processed')
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32)
    
    # Evaluate
    evaluator = GANEvaluator()
    results = evaluator.comprehensive_evaluation(gan.generator, dataloader)
    
    # Generate report
    report = evaluator.generate_evaluation_report(results)
    evaluator.plot_evaluation_results(results)
    """

if __name__ == "__main__":
    main()