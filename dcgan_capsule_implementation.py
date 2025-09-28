#!/usr/bin/env python3
"""
Capsule Defect Synthetic Data Generator using DCGAN
Author: AI Assistant
Description: Complete implementation for generating synthetic images of damaged capsules
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import json
import cv2
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class CapsuleDataset(Dataset):
    """Custom dataset for capsule images with defect labels"""
    
    def __init__(self, data_dir, transform=None, image_size=128):
        self.data_dir = data_dir
        self.transform = transform
        self.image_size = image_size
        self.images = []
        self.labels = []
        
        # Define defect categories
        self.defect_types = {
            'normal': 0,
            'broken': 1,
            'crushed': 2,
            'improperly_closed': 3,
            'dented': 4,
            'color_defect': 5
        }
        
        self.load_dataset()
        
    def load_dataset(self):
        """Load and categorize capsule images"""
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_path = os.path.join(root, file)
                    # Simple labeling based on folder structure or filename
                    label = self.categorize_image(image_path)
                    self.images.append(image_path)
                    self.labels.append(label)
    
    def categorize_image(self, image_path):
        """Categorize image based on path or filename"""
        path_lower = image_path.lower()
        
        if 'broken' in path_lower or 'crack' in path_lower:
            return self.defect_types['broken']
        elif 'crush' in path_lower or 'damage' in path_lower:
            return self.defect_types['crushed']
        elif 'open' in path_lower or 'close' in path_lower:
            return self.defect_types['improperly_closed']
        elif 'dent' in path_lower:
            return self.defect_types['dented']
        elif 'color' in path_lower:
            return self.defect_types['color_defect']
        else:
            return self.defect_types['normal']
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_path = self.images[idx]
        label = self.labels[idx]
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

class Generator(nn.Module):
    """DCGAN Generator for capsule image generation"""
    
    def __init__(self, noise_dim=100, num_classes=6, embed_dim=50, channels=3):
        super(Generator, self).__init__()
        
        self.noise_dim = noise_dim
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        
        # Label embedding
        self.label_embed = nn.Embedding(num_classes, embed_dim)
        
        # Generator layers
        self.init_size = 4
        self.l1 = nn.Sequential(nn.Linear(noise_dim + embed_dim, 1024 * self.init_size ** 2))
        
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(1024),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(1024, 512, 3, stride=1, padding=1),
            nn.BatchNorm2d(512, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Upsample(scale_factor=2),
            nn.Conv2d(512, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, channels, 3, stride=1, padding=1),
            nn.Tanh(),
        )
        
    def forward(self, noise, labels):
        # Combine noise and label embeddings
        label_embedding = self.label_embed(labels)
        gen_input = torch.cat((noise, label_embedding), -1)
        
        # Generate image
        out = self.l1(gen_input)
        out = out.view(out.shape[0], 1024, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img

class Discriminator(nn.Module):
    """DCGAN Discriminator for capsule authenticity and defect classification"""
    
    def __init__(self, channels=3, num_classes=6):
        super(Discriminator, self).__init__()
        
        self.num_classes = num_classes
        
        def discriminator_block(in_filters, out_filters, normalize=True):
            layers = [nn.Conv2d(in_filters, out_filters, 4, 2, 1)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        
        self.model = nn.Sequential(
            *discriminator_block(channels, 64, normalize=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            *discriminator_block(512, 1024),
        )
        
        # Calculate size after convolutions
        ds_size = 128 // 2 ** 5  # 5 downsampling layers
        
        # Adversarial and auxiliary classifiers
        self.adv_layer = nn.Sequential(
            nn.Linear(1024 * ds_size ** 2, 1),
            nn.Sigmoid()
        )
        self.aux_layer = nn.Sequential(
            nn.Linear(1024 * ds_size ** 2, num_classes)
        )
        
    def forward(self, img):
        out = self.model(img)
        out = out.view(out.shape[0], -1)
        
        validity = self.adv_layer(out)
        label = self.aux_layer(out)
        
        return validity, label

class CapsuleGAN:
    """Main GAN class for training and generation"""
    
    def __init__(self, lr=0.0002, b1=0.5, b2=0.999, latent_dim=100, num_classes=6):
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        
        # Initialize generator and discriminator
        self.generator = Generator(latent_dim, num_classes).to(device)
        self.discriminator = Discriminator(num_classes=num_classes).to(device)
        
        # Loss functions
        self.adversarial_loss = nn.BCELoss()
        self.auxiliary_loss = nn.CrossEntropyLoss()
        
        # Optimizers
        self.optimizer_G = optim.Adam(
            self.generator.parameters(), lr=lr, betas=(b1, b2)
        )
        self.optimizer_D = optim.Adam(
            self.discriminator.parameters(), lr=lr, betas=(b1, b2)
        )
        
        # Training history
        self.losses_G = []
        self.losses_D = []
        
    def train(self, dataloader, epochs=100, save_interval=10):
        """Train the GAN"""
        
        for epoch in range(epochs):
            for i, (imgs, labels) in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")):
                
                batch_size = imgs.shape[0]
                
                # Real and fake labels
                valid = torch.ones(batch_size, 1, dtype=torch.float32, device=device)
                fake = torch.zeros(batch_size, 1, dtype=torch.float32, device=device)
                
                # Configure input
                real_imgs = imgs.to(device).float()
                labels = labels.to(device)
                
                # ---------------------
                #  Train Discriminator
                # ---------------------
                
                self.optimizer_D.zero_grad()
                
                # Sample noise and labels for generator
                z = torch.randn(batch_size, self.latent_dim, device=device)
                gen_labels = torch.randint(0, self.num_classes, (batch_size,), device=device)
                
                # Generate fake images
                gen_imgs = self.generator(z, gen_labels)
                
                # Real images
                real_pred, real_aux = self.discriminator(real_imgs)
                d_real_loss = (self.adversarial_loss(real_pred, valid) + 
                              self.auxiliary_loss(real_aux, labels)) / 2
                
                # Fake images
                fake_pred, fake_aux = self.discriminator(gen_imgs.detach())
                d_fake_loss = (self.adversarial_loss(fake_pred, fake) + 
                              self.auxiliary_loss(fake_aux, gen_labels)) / 2
                
                # Total discriminator loss
                d_loss = (d_real_loss + d_fake_loss) / 2
                d_loss.backward()
                self.optimizer_D.step()
                
                # -----------------
                #  Train Generator
                # -----------------
                
                self.optimizer_G.zero_grad()
                
                # Generate fake images
                gen_imgs = self.generator(z, gen_labels)
                
                # Generator wants discriminator to classify fake images as real
                validity, pred_label = self.discriminator(gen_imgs)
                g_loss = (self.adversarial_loss(validity, valid) + 
                         self.auxiliary_loss(pred_label, gen_labels)) / 2
                
                g_loss.backward()
                self.optimizer_G.step()
                
                # Log losses
                if i % 50 == 0:
                    print(f"[Epoch {epoch+1}/{epochs}] [Batch {i}/{len(dataloader)}] "
                          f"[D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]")
            
            # Save losses
            self.losses_D.append(d_loss.item())
            self.losses_G.append(g_loss.item())
            
            # Save sample images
            if epoch % save_interval == 0:
                self.save_sample_images(epoch)
                
        print("Training completed!")
    
    def save_sample_images(self, epoch, num_samples=25):
        """Save sample generated images"""
        self.generator.eval()
        
        with torch.no_grad():
            # Sample noise
            z = torch.randn(num_samples, self.latent_dim, device=device)
            
            # Sample random labels
            labels = torch.randint(0, self.num_classes, (num_samples,), device=device)
            
            # Generate images
            gen_imgs = self.generator(z, labels)
            
            # Denormalize images
            gen_imgs = (gen_imgs + 1) / 2
            
            # Create grid
            grid = torchvision.utils.make_grid(gen_imgs, nrow=5, padding=2)
            
            # Save image
            os.makedirs("outputs", exist_ok=True)
            torchvision.utils.save_image(grid, f"outputs/epoch_{epoch:04d}.png")
            
        self.generator.train()
    
    def generate_samples(self, num_samples=10, defect_type=None):
        """Generate synthetic capsule images"""
        self.generator.eval()
        
        with torch.no_grad():
            # Sample noise
            z = torch.randn(num_samples, self.latent_dim, device=device)
            
            # Set labels
            if defect_type is not None:
                labels = torch.full((num_samples,), defect_type, device=device)
            else:
                labels = torch.randint(0, self.num_classes, (num_samples,), device=device)
            
            # Generate images
            gen_imgs = self.generator(z, labels)
            
            # Denormalize
            gen_imgs = (gen_imgs + 1) / 2
            
        return gen_imgs, labels
    
    def save_model(self, path="models/capsule_gan.pth"):
        """Save the trained model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'generator': self.generator.state_dict(),
            'discriminator': self.discriminator.state_dict(),
            'optimizer_G': self.optimizer_G.state_dict(),
            'optimizer_D': self.optimizer_D.state_dict(),
            'losses_G': self.losses_G,
            'losses_D': self.losses_D
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path="models/capsule_gan.pth"):
        """Load a trained model"""
        checkpoint = torch.load(path, map_location=device)
        self.generator.load_state_dict(checkpoint['generator'])
        self.discriminator.load_state_dict(checkpoint['discriminator'])
        self.optimizer_G.load_state_dict(checkpoint['optimizer_G'])
        self.optimizer_D.load_state_dict(checkpoint['optimizer_D'])
        self.losses_G = checkpoint['losses_G']
        self.losses_D = checkpoint['losses_D']
        print(f"Model loaded from {path}")

def create_data_transforms(image_size=128):
    """Create data transformations"""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize to [-1, 1]
    ])

def evaluate_model(gan, dataloader):
    """Basic evaluation of the trained model"""
    gan.generator.eval()
    
    # Generate sample images for each defect type
    for defect_type in range(gan.num_classes):
        samples, labels = gan.generate_samples(num_samples=5, defect_type=defect_type)
        
        # Create grid and save
        grid = torchvision.utils.make_grid(samples, nrow=5, padding=2)
        os.makedirs("evaluation", exist_ok=True)
        torchvision.utils.save_image(grid, f"evaluation/defect_type_{defect_type}.png")
    
    # Plot training losses
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(gan.losses_G, label='Generator Loss')
    plt.title('Generator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(gan.losses_D, label='Discriminator Loss')
    plt.title('Discriminator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("evaluation/training_losses.png")
    plt.show()

def main():
    """Main training function"""
    
    # Configuration
    config = {
        'data_dir': 'data/capsules',  # Update this path
        'batch_size': 32,
        'epochs': 200,
        'lr': 0.0002,
        'image_size': 128,
        'latent_dim': 100,
        'num_classes': 6
    }
    
    # Create data transforms
    transform = create_data_transforms(config['image_size'])
    
    # Load dataset
    try:
        dataset = CapsuleDataset(
            data_dir=config['data_dir'],
            transform=transform,
            image_size=config['image_size']
        )
        
        dataloader = DataLoader(
            dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        print(f"Dataset loaded: {len(dataset)} images")
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Creating dummy dataset for demonstration...")
        
        # Create dummy data for demonstration
        dummy_data = torch.randn(100, 3, config['image_size'], config['image_size'])
        dummy_labels = torch.randint(0, config['num_classes'], (100,))
        dummy_dataset = torch.utils.data.TensorDataset(dummy_data, dummy_labels)
        dataloader = DataLoader(dummy_dataset, batch_size=config['batch_size'], shuffle=True)
    
    # Initialize GAN
    gan = CapsuleGAN(
        lr=config['lr'],
        latent_dim=config['latent_dim'],
        num_classes=config['num_classes']
    )
    
    print("Starting training...")
    
    # Train the model
    gan.train(dataloader, epochs=config['epochs'], save_interval=20)
    
    # Save the trained model
    gan.save_model()
    
    # Evaluate the model
    evaluate_model(gan, dataloader)
    
    print("Training and evaluation completed!")

if __name__ == "__main__":
    main()