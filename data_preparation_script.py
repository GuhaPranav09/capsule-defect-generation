#!/usr/bin/env python3
"""
Data Preparation Script for Capsule Defect Detection
Downloads and prepares data from Roboflow and other sources
"""

import os
import requests
import zipfile
import shutil
import json
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import albumentations as A
from pathlib import Path

class DatasetPreparator:
    """Handles dataset downloading, preprocessing, and augmentation"""
    
    def __init__(self, base_dir="data"):
        self.base_dir = Path(base_dir)
        self.raw_dir = self.base_dir / "raw"
        self.processed_dir = self.base_dir / "processed"
        self.augmented_dir = self.base_dir / "augmented"
        
        # Create directories
        for dir_path in [self.raw_dir, self.processed_dir, self.augmented_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Defect categories mapping
        self.defect_mapping = {
            'normal': 0,
            'good': 0,
            'clean': 0,
            'broken': 1,
            'crack': 1,
            'damaged': 1,
            'crushed': 2,
            'deformed': 2,
            'open': 3,
            'improperly_closed': 3,
            'loose': 3,
            'dented': 4,
            'color_defect': 5,
            'discoloration': 5,
            'stain': 5
        }
    
    def download_roboflow_dataset(self, api_key, workspace, project, version=1):
        """Download dataset from Roboflow"""
        try:
            from roboflow import Roboflow
            
            rf = Roboflow(api_key=api_key)
            project_obj = rf.workspace(workspace).project(project)
            dataset = project_obj.version(version).download("yolov8")
            
            # Move to raw directory
            dataset_path = self.raw_dir / f"{project}_v{version}"
            if os.path.exists(dataset.location):
                shutil.move(dataset.location, str(dataset_path))
            
            print(f"Downloaded {project} dataset to {dataset_path}")
            return dataset_path
            
        except ImportError:
            print("Roboflow library not installed. Please install: pip install roboflow")
            return None
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            return None
    
    def download_sample_datasets(self):
        """Download sample datasets for demonstration"""
        datasets = [
            {
                'name': 'pill_inspection',
                'workspace': 'tim-4ijf0',
                'project': 'pill-inspection-od'
            },
            {
                'name': 'capsule_quality',
                'workspace': 'try-pgxkc',
                'project': 'capsule-gc6rg'
            }
        ]
        
        api_key = input("Enter your Roboflow API key (or 'skip' to use dummy data): ")
        
        if api_key.lower() == 'skip':
            self.create_dummy_dataset()
            return
        
        for dataset_info in datasets:
            self.download_roboflow_dataset(
                api_key, 
                dataset_info['workspace'], 
                dataset_info['project']
            )
    
    def create_dummy_dataset(self):
        """Create dummy dataset for testing"""
        print("Creating dummy dataset for demonstration...")
        
        dummy_dir = self.raw_dir / "dummy_capsules"
        dummy_dir.mkdir(exist_ok=True)
        
        # Create sample images for each defect type
        defect_types = ['normal', 'broken', 'crushed', 'open', 'dented', 'color_defect']
        
        for defect in defect_types:
            defect_dir = dummy_dir / defect
            defect_dir.mkdir(exist_ok=True)
            
            for i in range(20):  # 20 images per defect type
                # Create synthetic capsule image
                img = self.create_synthetic_capsule(defect, size=128)
                img_path = defect_dir / f"{defect}_{i:03d}.png"
                cv2.imwrite(str(img_path), img)
        
        print(f"Created dummy dataset at {dummy_dir}")
    
    def create_synthetic_capsule(self, defect_type, size=128):
        """Create synthetic capsule image with specified defect"""
        # Create base capsule shape
        img = np.ones((size, size, 3), dtype=np.uint8) * 255
        
        # Capsule body (oval)
        center = (size//2, size//2)
        axes = (size//3, size//4)
        
        # Base capsule colors (blue and white typical)
        if 'color' in defect_type:
            color1 = (0, 255, 255)  # Yellow (defective color)
            color2 = (255, 255, 0)  # Cyan (defective color)
        else:
            color1 = (255, 100, 0)  # Blue
            color2 = (255, 255, 255)  # White
        
        # Draw capsule halves
        cv2.ellipse(img, center, axes, 0, 0, 180, color1, -1)
        cv2.ellipse(img, center, axes, 0, 180, 360, color2, -1)
        
        # Add defects based on type
        if defect_type == 'broken':
            # Add crack lines
            cv2.line(img, (center[0]-20, center[1]-10), (center[0]+20, center[1]+10), (0, 0, 0), 3)
            cv2.line(img, (center[0]-15, center[1]+5), (center[0]+15, center[1]-15), (0, 0, 0), 2)
        
        elif defect_type == 'crushed':
            # Deform the shape
            pts = np.array([[center[0]-30, center[1]-20], [center[0]+25, center[1]-15], 
                           [center[0]+30, center[1]+20], [center[0]-25, center[1]+15]], np.int32)
            cv2.fillPoly(img, [pts], (128, 128, 128))
        
        elif defect_type == 'open':
            # Add gap between halves
            cv2.rectangle(img, (center[0]-axes[0], center[1]-5), 
                         (center[0]+axes[0], center[1]+5), (255, 255, 255), -1)
        
        elif defect_type == 'dented':
            # Add small circular dent
            cv2.circle(img, (center[0]+10, center[1]-15), 8, (100, 100, 100), -1)
        
        # Add some noise for realism
        noise = np.random.normal(0, 5, img.shape).astype(np.uint8)
        img = cv2.add(img, noise)
        
        return img
    
    def parse_yolo_annotations(self, annotation_path, image_path):
        """Parse YOLO format annotations"""
        if not os.path.exists(annotation_path):
            return []
        
        annotations = []
        with open(annotation_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    annotations.append({
                        'class_id': class_id,
                        'bbox': [x_center, y_center, width, height]
                    })
        
        return annotations
    
    def process_raw_dataset(self, dataset_path):
        """Process raw dataset and organize by defect types"""
        dataset_path = Path(dataset_path)
        
        if not dataset_path.exists():
            print(f"Dataset path {dataset_path} does not exist")
            return
        
        # Look for images in train/valid/test directories
        for split in ['train', 'valid', 'test']:
            split_dir = dataset_path / split
            if not split_dir.exists():
                continue
            
            images_dir = split_dir / 'images'
            labels_dir = split_dir / 'labels'
            
            if not images_dir.exists():
                continue
            
            print(f"Processing {split} split...")
            
            for img_file in tqdm(list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))):
                # Get corresponding annotation file
                ann_file = labels_dir / (img_file.stem + '.txt')
                
                # Load image
                img = cv2.imread(str(img_file))
                if img is None:
                    continue
                
                # Parse annotations
                annotations = self.parse_yolo_annotations(ann_file, img_file)
                
                # Determine defect type from annotations or filename
                defect_type = self.determine_defect_type(annotations, img_file.name)
                
                # Save processed image
                output_dir = self.processed_dir / split / defect_type
                output_dir.mkdir(parents=True, exist_ok=True)
                
                output_path = output_dir / img_file.name
                
                # Resize and save
                img_resized = cv2.resize(img, (128, 128))
                cv2.imwrite(str(output_path), img_resized)
    
    def determine_defect_type(self, annotations, filename):
        """Determine defect type from annotations or filename"""
        filename_lower = filename.lower()
        
        # Check filename for defect keywords
        for keyword, class_id in self.defect_mapping.items():
            if keyword in filename_lower:
                return list(self.defect_mapping.keys())[class_id]
        
        # If no clear indication, assume normal
        return 'normal'
    
    def create_augmentation_pipeline(self):
        """Create augmentation pipeline for data augmentation"""
        return A.Compose([
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=30, p=0.7),
            A.RandomBrightnessContrast(p=0.8),
            A.GaussianBlur(blur_limit=3, p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.HueSaturationValue(p=0.5),
            A.RandomGamma(p=0.3),
            A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.3),
            A.GridDistortion(p=0.2),
            A.OpticalDistortion(distort_limit=0.1, shift_limit=0.1, p=0.2)
        ])
    
    def augment_dataset(self, multiplier=5):
        """Augment processed dataset"""
        print("Starting data augmentation...")
        
        transform = self.create_augmentation_pipeline()
        
        for split in ['train', 'valid', 'test']:
            split_dir = self.processed_dir / split
            if not split_dir.exists():
                continue
            
            aug_split_dir = self.augmented_dir / split
            aug_split_dir.mkdir(parents=True, exist_ok=True)
            
            for defect_dir in split_dir.iterdir():
                if not defect_dir.is_dir():
                    continue
                
                defect_name = defect_dir.name
                aug_defect_dir = aug_split_dir / defect_name
                aug_defect_dir.mkdir(exist_ok=True)
                
                print(f"Augmenting {split}/{defect_name}...")
                
                # Copy original images
                for img_file in defect_dir.glob('*.jpg') or defect_dir.glob('*.png'):
                    shutil.copy2(img_file, aug_defect_dir)
                
                # Generate augmented images
                img_files = list(defect_dir.glob('*.jpg')) + list(defect_dir.glob('*.png'))
                
                for img_file in tqdm(img_files):
                    img = cv2.imread(str(img_file))
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    for i in range(multiplier):
                        # Apply augmentation
                        augmented = transform(image=img_rgb)['image']
                        augmented_bgr = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)
                        
                        # Save augmented image
                        aug_filename = f"{img_file.stem}_aug_{i}{img_file.suffix}"
                        aug_path = aug_defect_dir / aug_filename
                        cv2.imwrite(str(aug_path), augmented_bgr)
    
    def analyze_dataset(self, dataset_dir):
        """Analyze dataset statistics"""
        dataset_dir = Path(dataset_dir)
        
        stats = {}
        total_images = 0
        
        for split in ['train', 'valid', 'test']:
            split_dir = dataset_dir / split
            if not split_dir.exists():
                continue
            
            stats[split] = {}
            
            for defect_dir in split_dir.iterdir():
                if not defect_dir.is_dir():
                    continue
                
                defect_name = defect_dir.name
                img_count = len(list(defect_dir.glob('*.jpg')) + list(defect_dir.glob('*.png')))
                
                stats[split][defect_name] = img_count
                total_images += img_count
        
        # Print statistics
        print("\n=== Dataset Statistics ===")
        print(f"Total images: {total_images}")
        
        for split, split_stats in stats.items():
            print(f"\n{split.upper()} Split:")
            for defect, count in split_stats.items():
                print(f"  {defect}: {count} images")
        
        # Visualize statistics
        self.plot_dataset_statistics(stats)
        
        return stats
    
    def plot_dataset_statistics(self, stats):
        """Plot dataset statistics"""
        fig, axes = plt.subplots(1, len(stats), figsize=(15, 5))
        if len(stats) == 1:
            axes = [axes]
        
        for i, (split, split_stats) in enumerate(stats.items()):
            defects = list(split_stats.keys())
            counts = list(split_stats.values())
            
            axes[i].bar(defects, counts)
            axes[i].set_title(f'{split.upper()} Split')
            axes[i].set_xlabel('Defect Type')
            axes[i].set_ylabel('Number of Images')
            axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(self.base_dir / 'dataset_statistics.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_dataset_splits(self, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
        """Create train/validation/test splits"""
        from sklearn.model_selection import train_test_split
        
        # Collect all processed images
        all_images = []
        for img_file in self.processed_dir.rglob('*.jpg'):
            all_images.append(img_file)
        for img_file in self.processed_dir.rglob('*.png'):
            all_images.append(img_file)
        
        if not all_images:
            print("No processed images found. Please run process_raw_dataset first.")
            return
        
        # Split the data
        train_files, temp_files = train_test_split(all_images, test_size=(1-train_ratio), random_state=42)
        val_files, test_files = train_test_split(temp_files, test_size=(test_ratio/(val_ratio+test_ratio)), random_state=42)
        
        # Organize into split directories
        splits = {'train': train_files, 'valid': val_files, 'test': test_files}
        
        for split_name, files in splits.items():
            for file_path in files:
                # Determine defect type from parent directory
                defect_type = file_path.parent.name
                
                # Create destination directory
                dest_dir = self.processed_dir / split_name / defect_type
                dest_dir.mkdir(parents=True, exist_ok=True)
                
                # Copy file if not already in correct location
                dest_file = dest_dir / file_path.name
                if not dest_file.exists():
                    shutil.copy2(file_path, dest_file)
        
        print("Dataset splits created successfully!")

def main():
    """Main function for data preparation"""
    preparator = DatasetPreparator()
    
    print("=== Capsule Defect Dataset Preparation ===")
    print("1. Download sample datasets")
    print("2. Process raw datasets")
    print("3. Augment datasets")
    print("4. Analyze datasets")
    print("5. Full pipeline (download + process + augment)")
    
    choice = input("Enter your choice (1-5): ")
    
    if choice == '1':
        preparator.download_sample_datasets()
    
    elif choice == '2':
        dataset_path = input("Enter dataset path (or press Enter for dummy): ")
        if not dataset_path:
            preparator.create_dummy_dataset()
            dataset_path = preparator.raw_dir / "dummy_capsules"
        preparator.process_raw_dataset(dataset_path)
    
    elif choice == '3':
        multiplier = int(input("Enter augmentation multiplier (default 5): ") or 5)
        preparator.augment_dataset(multiplier)
    
    elif choice == '4':
        dataset_dir = input("Enter dataset directory (processed/augmented): ")
        if not dataset_dir:
            dataset_dir = preparator.processed_dir
        preparator.analyze_dataset(dataset_dir)
    
    elif choice == '5':
        # Full pipeline
        preparator.download_sample_datasets()
        
        # Process all datasets in raw directory
        for dataset_dir in preparator.raw_dir.iterdir():
            if dataset_dir.is_dir():
                preparator.process_raw_dataset(dataset_dir)
        
        # Create splits
        preparator.create_dataset_splits()
        
        # Augment dataset
        preparator.augment_dataset()
        
        # Analyze final dataset
        preparator.analyze_dataset(preparator.augmented_dir)
        
        print("\nFull pipeline completed! Your dataset is ready for training.")
    
    else:
        print("Invalid choice!")

if __name__ == "__main__":
    main()