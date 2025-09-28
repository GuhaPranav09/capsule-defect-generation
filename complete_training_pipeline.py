#!/usr/bin/env python3
"""
Complete Training Pipeline for Capsule Defect Synthetic Data Generation
Integrates data preparation, training, and evaluation
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import logging
from datetime import datetime
import json
import wandb  # Optional: for experiment tracking

# Import our custom modules
try:
    from data_preparation_script import DatasetPreparator, CapsuleDataset, create_data_transforms
    from dcgan_capsule_implementation import CapsuleGAN
    from evaluation_metrics_script import GANEvaluator
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure all modules are in the same directory or PYTHONPATH")
    sys.exit(1)

class TrainingPipeline:
    """Complete training pipeline for capsule defect generation"""
    
    def __init__(self, config_path="config.yaml"):
        self.config = self.load_config(config_path)
        self.setup_logging()
        self.setup_directories()
        
        # Initialize components
        self.data_preparator = None
        self.gan = None
        self.evaluator = None
        
        # Training state
        self.current_epoch = 0
        self.best_fid = float('inf')
        
    def load_config(self, config_path):
        """Load configuration from YAML file"""
        default_config = {
            'data': {
                'data_dir': 'data/capsules',
                'image_size': 128,
                'batch_size': 32,
                'num_workers': 4,
                'augmentation_multiplier': 5
            },
            'model': {
                'latent_dim': 100,
                'num_classes': 6,
                'lr': 0.0002,
                'beta1': 0.5,
                'beta2': 0.999
            },
            'training': {
                'epochs': 200,
                'save_interval': 20,
                'eval_interval': 50,
                'early_stopping_patience': 50
            },
            'evaluation': {
                'num_generated_samples': 1000,
                'fid_threshold': 50.0,
                'metrics': ['fid', 'is', 'lpips', 'ssim', 'diversity']
            },
            'output': {
                'experiment_name': 'capsule_defect_gan',
                'save_dir': 'experiments',
                'checkpoint_dir': 'checkpoints',
                'results_dir': 'results'
            },
            'wandb': {
                'enabled': False,
                'project': 'capsule-defect-generation',
                'entity': None
            }
        }
        
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                user_config = yaml.safe_load(f)
            # Merge configs (user config overrides default)
            config = self.deep_update(default_config, user_config)
        else:
            config = default_config
            # Save default config
            with open(config_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)
            print(f"Created default config at {config_path}")
        
        return config
    
    def deep_update(self, base_dict, update_dict):
        """Recursively update nested dictionary"""
        for key, value in update_dict.items():
            if isinstance(value, dict) and key in base_dict:
                base_dict[key] = self.deep_update(base_dict[key], value)
            else:
                base_dict[key] = value
        return base_dict
    
    def setup_logging(self):
        """Setup logging configuration"""
        log_dir = Path(self.config['output']['save_dir']) / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        
        log_file = log_dir / f"{self.config['output']['experiment_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Training pipeline initialized")
        self.logger.info(f"Configuration: {json.dumps(self.config, indent=2)}")
    
    def setup_directories(self):
        """Create necessary directories"""
        base_dir = Path(self.config['output']['save_dir'])
        
        self.dirs = {
            'base': base_dir,
            'checkpoints': base_dir / self.config['output']['checkpoint_dir'],
            'results': base_dir / self.config['output']['results_dir'],
            'samples': base_dir / 'samples',
            'evaluation': base_dir / 'evaluation',
            'logs': base_dir / 'logs'
        }
        
        for dir_path in self.dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def setup_wandb(self):
        """Setup Weights & Biases tracking"""
        if self.config['wandb']['enabled']:
            try:
                wandb.init(
                    project=self.config['wandb']['project'],
                    entity=self.config['wandb']['entity'],
                    name=self.config['output']['experiment_name'],
                    config=self.config
                )
                self.logger.info("Weights & Biases initialized")
            except Exception as e:
                self.logger.warning(f"Failed to initialize wandb: {e}")
                self.config['wandb']['enabled'] = False
    
    def prepare_data(self):
        """Prepare datasets for training"""
        self.logger.info("Starting data preparation...")
        
        self.data_preparator = DatasetPreparator(self.config['data']['data_dir'])
        
        # Check if processed data exists
        processed_dir = Path(self.config['data']['data_dir']) / 'processed'
        if not processed_dir.exists() or len(list(processed_dir.rglob('*.jpg'))) == 0:
            self.logger.info("No processed data found. Starting data preparation pipeline...")
            
            # Download datasets (or create dummy data)
            self.data_preparator.download_sample_datasets()
            
            # Process raw datasets
            raw_dir = Path(self.config['data']['data_dir']) / 'raw'
            for dataset_dir in raw_dir.iterdir():
                if dataset_dir.is_dir():
                    self.data_preparator.process_raw_dataset(dataset_dir)
            
            # Create splits
            self.data_preparator.create_dataset_splits()
            
            # Augment data
            multiplier = self.config['data']['augmentation_multiplier']
            self.data_preparator.augment_dataset(multiplier)
        else:
            self.logger.info("Found existing processed data")
        
        # Analyze dataset
        stats = self.data_preparator.analyze_dataset(processed_dir)
        self.logger.info(f"Dataset statistics: {stats}")
        
        return stats
    
    def create_data_loaders(self):
        """Create data loaders for training"""
        transform = create_data_transforms(self.config['data']['image_size'])
        
        # Training dataset
        train_dataset = CapsuleDataset(
            data_dir=Path(self.config['data']['data_dir']) / 'processed' / 'train',
            transform=transform,
            image_size=self.config['data']['image_size']
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=True,
            num_workers=self.config['data']['num_workers'],
            pin_memory=True
        )
        
        # Validation dataset
        val_dataset = CapsuleDataset(
            data_dir=Path(self.config['data']['data_dir']) / 'processed' / 'valid',
            transform=transform,
            image_size=self.config['data']['image_size']
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=False,
            num_workers=self.config['data']['num_workers'],
            pin_memory=True
        )
        
        self.logger.info(f"Created data loaders - Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        
        return train_loader, val_loader
    
    def initialize_model(self):
        """Initialize GAN model"""
        self.gan = CapsuleGAN(
            lr=self.config['model']['lr'],
            b1=self.config['model']['beta1'],
            b2=self.config['model']['beta2'],
            latent_dim=self.config['model']['latent_dim'],
            num_classes=self.config['model']['num_classes']
        )
        
        self.logger.info("GAN model initialized")
        return self.gan
    
    def train_model(self, train_loader, val_loader):
        """Train the GAN model with monitoring"""
        self.logger.info("Starting model training...")
        
        epochs = self.config['training']['epochs']
        save_interval = self.config['training']['save_interval']
        eval_interval = self.config['training']['eval_interval']
        
        # Training loop with custom monitoring
        for epoch in range(epochs):
            self.current_epoch = epoch
            
            # Train for one epoch
            epoch_losses = self._train_epoch(train_loader, epoch)
            
            # Log losses
            self.logger.info(f"Epoch {epoch+1}/{epochs} - "
                           f"G_loss: {epoch_losses['g_loss']:.4f}, "
                           f"D_loss: {epoch_losses['d_loss']:.4f}")
            
            # Log to wandb
            if self.config['wandb']['enabled']:
                wandb.log({
                    'epoch': epoch,
                    'generator_loss': epoch_losses['g_loss'],
                    'discriminator_loss': epoch_losses['d_loss']
                })
            
            # Save samples
            if epoch % save_interval == 0:
                self._save_sample_images(epoch)
            
            # Evaluation
            if epoch % eval_interval == 0:
                eval_results = self._evaluate_model(val_loader, epoch)
                
                # Check for improvement
                if eval_results['fid'] < self.best_fid:
                    self.best_fid = eval_results['fid']
                    self._save_checkpoint(epoch, is_best=True)
                    self.logger.info(f"New best FID: {self.best_fid:.2f}")
                
                # Log evaluation results
                if self.config['wandb']['enabled']:
                    wandb.log(eval_results)
            
            # Regular checkpoint
            if epoch % save_interval == 0:
                self._save_checkpoint(epoch)
        
        self.logger.info("Training completed!")
    
    def _train_epoch(self, dataloader, epoch):
        """Train for one epoch"""
        total_g_loss = 0
        total_d_loss = 0
        num_batches = len(dataloader)
        
        for i, (imgs, labels) in enumerate(dataloader):
            batch_size = imgs.shape[0]
            
            # Move to device
            device = next(self.gan.generator.parameters()).device
            real_imgs = imgs.to(device).float()
            labels = labels.to(device)
            
            # Train discriminator
            d_loss = self._train_discriminator_step(real_imgs, labels, batch_size)
            
            # Train generator
            g_loss = self._train_generator_step(batch_size, labels)
            
            total_g_loss += g_loss
            total_d_loss += d_loss
            
            # Log progress
            if i % 50 == 0:
                self.logger.info(f"Epoch {epoch+1} [{i}/{num_batches}] - "
                               f"G: {g_loss:.4f}, D: {d_loss:.4f}")
        
        return {
            'g_loss': total_g_loss / num_batches,
            'd_loss': total_d_loss / num_batches
        }
    
    def _train_discriminator_step(self, real_imgs, labels, batch_size):
        """Single discriminator training step"""
        device = next(self.gan.discriminator.parameters()).device
        
        # Real and fake labels
        valid = torch.ones(batch_size, 1, dtype=torch.float32, device=device)
        fake = torch.zeros(batch_size, 1, dtype=torch.float32, device=device)
        
        self.gan.optimizer_D.zero_grad()
        
        # Sample noise and labels for generator
        z = torch.randn(batch_size, self.gan.latent_dim, device=device)
        gen_labels = torch.randint(0, self.gan.num_classes, (batch_size,), device=device)
        
        # Generate fake images
        gen_imgs = self.gan.generator(z, gen_labels)
        
        # Real images
        real_pred, real_aux = self.gan.discriminator(real_imgs)
        d_real_loss = (self.gan.adversarial_loss(real_pred, valid) + 
                      self.gan.auxiliary_loss(real_aux, labels)) / 2
        
        # Fake images
        fake_pred, fake_aux = self.gan.discriminator(gen_imgs.detach())
        d_fake_loss = (self.gan.adversarial_loss(fake_pred, fake) + 
                      self.gan.auxiliary_loss(fake_aux, gen_labels)) / 2
        
        # Total discriminator loss
        d_loss = (d_real_loss + d_fake_loss) / 2
        d_loss.backward()
        self.gan.optimizer_D.step()
        
        return d_loss.item()
    
    def _train_generator_step(self, batch_size, labels):
        """Single generator training step"""
        device = next(self.gan.generator.parameters()).device
        
        # Valid labels for generator
        valid = torch.ones(batch_size, 1, dtype=torch.float32, device=device)
        
        self.gan.optimizer_G.zero_grad()
        
        # Sample noise and labels
        z = torch.randn(batch_size, self.gan.latent_dim, device=device)
        gen_labels = torch.randint(0, self.gan.num_classes, (batch_size,), device=device)
        
        # Generate fake images
        gen_imgs = self.gan.generator(z, gen_labels)
        
        # Generator wants discriminator to classify fake images as real
        validity, pred_label = self.gan.discriminator(gen_imgs)
        g_loss = (self.gan.adversarial_loss(validity, valid) + 
                 self.gan.auxiliary_loss(pred_label, gen_labels)) / 2
        
        g_loss.backward()
        self.gan.optimizer_G.step()
        
        return g_loss.item()
    
    def _save_sample_images(self, epoch):
        """Save sample generated images"""
        sample_dir = self.dirs['samples']
        
        self.gan.generator.eval()
        with torch.no_grad():
            # Generate samples for each defect type
            device = next(self.gan.generator.parameters()).device
            
            all_samples = []
            for defect_type in range(self.gan.num_classes):
                z = torch.randn(5, self.gan.latent_dim, device=device)
                labels = torch.full((5,), defect_type, device=device)
                samples = self.gan.generator(z, labels)
                all_samples.append(samples)
            
            # Create grid
            all_samples = torch.cat(all_samples, dim=0)
            all_samples = (all_samples + 1) / 2  # Denormalize
            
            import torchvision
            grid = torchvision.utils.make_grid(all_samples, nrow=5, padding=2)
            torchvision.utils.save_image(grid, sample_dir / f"epoch_{epoch:04d}.png")
        
        self.gan.generator.train()
    
    def _evaluate_model(self, val_loader, epoch):
        """Evaluate model performance"""
        if self.evaluator is None:
            self.evaluator = GANEvaluator()
        
        self.logger.info(f"Evaluating model at epoch {epoch}...")
        
        try:
            # Quick evaluation with fewer samples
            results = self.evaluator.comprehensive_evaluation(
                self.gan.generator, 
                val_loader, 
                num_generated=min(500, self.config['evaluation']['num_generated_samples'])
            )
            
            # Save evaluation results
            eval_file = self.dirs['evaluation'] / f"evaluation_epoch_{epoch:04d}.json"
            with open(eval_file, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Evaluation failed: {e}")
            return {'fid': float('inf')}
    
    def _save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint_path = self.dirs['checkpoints'] / f"checkpoint_epoch_{epoch:04d}.pth"
        
        checkpoint = {
            'epoch': epoch,
            'generator_state_dict': self.gan.generator.state_dict(),
            'discriminator_state_dict': self.gan.discriminator.state_dict(),
            'optimizer_G_state_dict': self.gan.optimizer_G.state_dict(),
            'optimizer_D_state_dict': self.gan.optimizer_D.state_dict(),
            'config': self.config,
            'best_fid': self.best_fid
        }
        
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = self.dirs['checkpoints'] / "best_model.pth"
            torch.save(checkpoint, best_path)
        
        # Keep only recent checkpoints (save space)
        self._cleanup_checkpoints()
    
    def _cleanup_checkpoints(self, keep_last=5):
        """Remove old checkpoints to save space"""
        checkpoints = list(self.dirs['checkpoints'].glob("checkpoint_epoch_*.pth"))
        if len(checkpoints) > keep_last:
            # Sort by epoch number
            checkpoints.sort(key=lambda x: int(x.stem.split('_')[-1]))
            # Remove oldest
            for old_checkpoint in checkpoints[:-keep_last]:
                old_checkpoint.unlink()
    
    def load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        self.gan.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.gan.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.gan.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        self.gan.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_fid = checkpoint.get('best_fid', float('inf'))
        
        self.logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def final_evaluation(self, val_loader):
        """Comprehensive final evaluation"""
        self.logger.info("Starting final comprehensive evaluation...")
        
        if self.evaluator is None:
            self.evaluator = GANEvaluator()
        
        # Load best model
        best_model_path = self.dirs['checkpoints'] / "best_model.pth"
        if best_model_path.exists():
            self.load_checkpoint(best_model_path)
            self.logger.info("Loaded best model for final evaluation")
        
        # Comprehensive evaluation
        results = self.evaluator.comprehensive_evaluation(
            self.gan.generator, 
            val_loader, 
            num_generated=self.config['evaluation']['num_generated_samples']
        )
        
        # Generate detailed report
        report_path = self.dirs['results'] / "final_evaluation_report.json"
        report = self.evaluator.generate_evaluation_report(results, report_path)
        
        # Plot results
        plot_path = self.dirs['results'] / "final_evaluation_plots.png"
        self.evaluator.plot_evaluation_results(results, plot_path)
        
        # Generate sample images for each defect type
        self._generate_final_samples()
        
        self.logger.info("Final evaluation completed")
        return results, report
    
    def _generate_final_samples(self, samples_per_defect=20):
        """Generate final sample images for each defect type"""
        self.logger.info("Generating final sample images...")
        
        final_samples_dir = self.dirs['results'] / 'final_samples'
        final_samples_dir.mkdir(exist_ok=True)
        
        self.gan.generator.eval()
        with torch.no_grad():
            device = next(self.gan.generator.parameters()).device
            
            defect_names = ['normal', 'broken', 'crushed', 'improperly_closed', 'dented', 'color_defect']
            
            for defect_type in range(self.gan.num_classes):
                defect_name = defect_names[defect_type] if defect_type < len(defect_names) else f'defect_{defect_type}'
                
                # Generate samples
                z = torch.randn(samples_per_defect, self.gan.latent_dim, device=device)
                labels = torch.full((samples_per_defect,), defect_type, device=device)
                samples = self.gan.generator(z, labels)
                
                # Denormalize and save
                samples = (samples + 1) / 2
                
                defect_dir = final_samples_dir / defect_name
                defect_dir.mkdir(exist_ok=True)
                
                import torchvision
                for i, sample in enumerate(samples):
                    torchvision.utils.save_image(
                        sample, 
                        defect_dir / f'{defect_name}_{i:03d}.png'
                    )
                
                # Create grid for defect type
                grid = torchvision.utils.make_grid(samples, nrow=5, padding=2)
                torchvision.utils.save_image(
                    grid, 
                    final_samples_dir / f'{defect_name}_grid.png'
                )
    
    def run_complete_pipeline(self):
        """Run the complete training pipeline"""
        try:
            # Setup
            self.setup_wandb()
            
            # Data preparation
            self.prepare_data()
            train_loader, val_loader = self.create_data_loaders()
            
            # Model initialization
            self.initialize_model()
            
            # Training
            self.train_model(train_loader, val_loader)
            
            # Final evaluation
            results, report = self.final_evaluation(val_loader)
            
            # Summary
            self.logger.info("=== Training Pipeline Completed Successfully ===")
            self.logger.info(f"Best FID Score: {self.best_fid:.2f}")
            self.logger.info(f"Final Results: {results}")
            self.logger.info(f"Results saved in: {self.dirs['results']}")
            
            return results, report
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            raise
        
        finally:
            # Cleanup
            if self.config['wandb']['enabled']:
                wandb.finish()

def create_config_template():
    """Create a configuration template"""
    config = {
        'data': {
            'data_dir': 'data/capsules',
            'image_size': 128,
            'batch_size': 32,
            'num_workers': 4,
            'augmentation_multiplier': 5
        },
        'model': {
            'latent_dim': 100,
            'num_classes': 6,
            'lr': 0.0002,
            'beta1': 0.5,
            'beta2': 0.999
        },
        'training': {
            'epochs': 200,
            'save_interval': 20,
            'eval_interval': 50,
            'early_stopping_patience': 50
        },
        'evaluation': {
            'num_generated_samples': 1000,
            'fid_threshold': 50.0,
            'metrics': ['fid', 'is', 'lpips', 'ssim', 'diversity']
        },
        'output': {
            'experiment_name': 'capsule_defect_gan',
            'save_dir': 'experiments',
            'checkpoint_dir': 'checkpoints',
            'results_dir': 'results'
        },
        'wandb': {
            'enabled': False,
            'project': 'capsule-defect-generation',
            'entity': None
        }
    }
    
    with open('config_template.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print("Configuration template created: config_template.yaml")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Capsule Defect GAN Training Pipeline')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--create-config', action='store_true',
                       help='Create a configuration template')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--eval-only', action='store_true',
                       help='Run evaluation only')
    
    args = parser.parse_args()
    
    if args.create_config:
        create_config_template()
        return
    
    # Initialize pipeline
    pipeline = TrainingPipeline(args.config)
    
    if args.eval_only:
        # Evaluation only
        pipeline.initialize_model()
        if args.resume:
            pipeline.load_checkpoint(args.resume)
        
        # Create data loaders
        _, val_loader = pipeline.create_data_loaders()
        
        # Run evaluation
        results, report = pipeline.final_evaluation(val_loader)
        print("Evaluation completed!")
        
    else:
        # Full training pipeline
        if args.resume:
            # Resume training
            pipeline.initialize_model()
            pipeline.load_checkpoint(args.resume)
            
            # Continue training
            _, val_loader = pipeline.create_data_loaders()
            pipeline.train_model(_, val_loader)
            pipeline.final_evaluation(val_loader)
        else:
            # Start from beginning
            pipeline.run_complete_pipeline()

if __name__ == "__main__":
    main()