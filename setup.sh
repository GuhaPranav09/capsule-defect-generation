#!/bin/bash

# Capsule Defect Generation - Quick Start Script
# This script sets up the complete environment and starts training

echo "=== Capsule Defect Generation Setup ==="
echo "This script will set up the complete environment for synthetic capsule defect generation"

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Create project directory
PROJECT_DIR="capsule_defect_generation"
echo "Creating project directory: $PROJECT_DIR"
mkdir -p $PROJECT_DIR
cd $PROJECT_DIR

# Create directory structure
echo "Creating directory structure..."
mkdir -p {data/{raw,processed,augmented},models,experiments,checkpoints,results,logs}

# Check Python installation
if ! command_exists python3; then
    echo "Error: Python 3 is not installed. Please install Python 3.8 or later."
    exit 1
fi

echo "Python 3 found: $(python3 --version)"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install required packages
echo "Installing required packages..."
cat > requirements.txt << EOF
# Core deep learning libraries
torch>=1.12.0
torchvision>=0.13.0
tensorflow>=2.8.0

# Computer vision and image processing
opencv-python>=4.5.0
Pillow>=8.3.0
scikit-image>=0.18.0
albumentations>=1.3.0

# Scientific computing
numpy>=1.21.0
scipy>=1.7.0
matplotlib>=3.5.0
seaborn>=0.11.0

# Machine learning utilities
scikit-learn>=1.0.0
tqdm>=4.62.0

# Data handling
PyYAML>=6.0
pandas>=1.3.0

# Evaluation metrics
lpips>=0.1.4

# Optional: Experiment tracking
wandb>=0.12.0

# Optional: Dataset handling
roboflow>=0.2.0

# Development tools
jupyter>=1.0.0
ipython>=7.0.0
EOF

pip install -r requirements.txt

echo "✓ Dependencies installed successfully"

# Create configuration file
echo "Creating default configuration..."
cat > config.yaml << EOF
data:
  data_dir: 'data/capsules'
  image_size: 128
  batch_size: 32
  num_workers: 4
  augmentation_multiplier: 5

model:
  latent_dim: 100
  num_classes: 6
  lr: 0.0002
  beta1: 0.5
  beta2: 0.999

training:
  epochs: 200
  save_interval: 20
  eval_interval: 50
  early_stopping_patience: 50

evaluation:
  num_generated_samples: 1000
  fid_threshold: 50.0
  metrics: ['fid', 'is', 'lpips', 'ssim', 'diversity']

output:
  experiment_name: 'capsule_defect_gan'
  save_dir: 'experiments'
  checkpoint_dir: 'checkpoints'
  results_dir: 'results'

wandb:
  enabled: false
  project: 'capsule-defect-generation'
  entity: null
EOF

echo "✓ Configuration file created"

# Create quick start Python script
cat > quick_start.py << 'EOF'
#!/usr/bin/env python3
"""
Quick Start Script for Capsule Defect Generation
Run this to start the complete pipeline
"""

import os
import sys
from pathlib import Path

def main():
    print("=== Capsule Defect Generation Quick Start ===")
    print()
    
    # Check if all required files are present
    required_files = [
        'data_preparation_script.py',
        'dcgan_capsule_implementation.py', 
        'evaluation_metrics_script.py',
        'complete_training_pipeline.py'
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print("❌ Missing required files:")
        for file in missing_files:
            print(f"  - {file}")
        print("\nPlease make sure all Python scripts are in the current directory.")
        print("You can download them from the artifacts created by the AI assistant.")
        return
    
    print("✓ All required files found")
    print()
    
    # Options menu
    print("Choose an option:")
    print("1. Run complete pipeline (recommended for first time)")
    print("2. Data preparation only")
    print("3. Training only (requires prepared data)")
    print("4. Evaluation only (requires trained model)")
    print("5. Create dummy dataset for testing")
    print("6. View configuration")
    
    choice = input("\nEnter your choice (1-6): ").strip()
    
    if choice == '1':
        # Complete pipeline
        print("\n🚀 Starting complete pipeline...")
        os.system('python3 complete_training_pipeline.py --config config.yaml')
        
    elif choice == '2':
        # Data preparation only
        print("\n📁 Starting data preparation...")
        os.system('python3 data_preparation_script.py')
        
    elif choice == '3':
        # Training only
        print("\n🎯 Starting training...")
        if not Path('data/processed').exists():
            print("❌ No processed data found. Please run data preparation first.")
            return
        os.system('python3 complete_training_pipeline.py --config config.yaml')
        
    elif choice == '4':
        # Evaluation only
        print("\n📊 Starting evaluation...")
        checkpoint_dir = Path('experiments/checkpoints')
        if not checkpoint_dir.exists() or not list(checkpoint_dir.glob('*.pth')):
            print("❌ No trained model found. Please run training first.")
            return
        
        # Find the best model
        best_model = checkpoint_dir / 'best_model.pth'
        if best_model.exists():
            os.system(f'python3 complete_training_pipeline.py --config config.yaml --eval-only --resume {best_model}')
        else:
            checkpoints = list(checkpoint_dir.glob('*.pth'))
            if checkpoints:
                latest = max(checkpoints, key=os.path.getctime)
                os.system(f'python3 complete_training_pipeline.py --config config.yaml --eval-only --resume {latest}')
        
    elif choice == '5':
        # Create dummy dataset
        print("\n🎲 Creating dummy dataset...")
        os.system('python3 -c "from data_preparation_script import DatasetPreparator; dp = DatasetPreparator(); dp.create_dummy_dataset(); print(\'Dummy dataset created!\')"')
        
    elif choice == '6':
        # View configuration
        print("\n📋 Current configuration:")
        with open('config.yaml', 'r') as f:
            print(f.read())
        
    else:
        print("❌ Invalid choice")
        return
    
    print("\n✅ Operation completed!")
    print("\n📁 Check the following directories for results:")
    print("  - experiments/results/     : Final evaluation results")
    print("  - experiments/samples/     : Generated sample images")
    print("  - experiments/checkpoints/ : Trained model checkpoints")
    print("  - logs/                    : Training logs")

if __name__ == '__main__':
    main()
EOF

chmod +x quick_start.py

# Create README file
cat > README.md << 'EOF'
# Capsule Defect Synthetic Data Generation

This project generates high-quality synthetic images of damaged medicine capsules using Deep Convolutional Generative Adversarial Networks (DCGAN) for training defect detection models.

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Run the setup script
chmod +x setup.sh
./setup.sh
```

### 2. Start Training
```bash
# Activate virtual environment
source venv/bin/activate

# Run quick start
python3 quick_start.py
```

### 3. Manual Steps (Alternative)

#### Data Preparation
```bash
python3 data_preparation_script.py
```

#### Training
```bash
python3 complete_training_pipeline.py --config config.yaml
```

#### Evaluation Only
```bash
python3 complete_training_pipeline.py --config config.yaml --eval-only --resume experiments/checkpoints/best_model.pth
```

## 📊 Expected Results

After training, you should achieve:
- **FID Score**: < 50 (lower is better)
- **Inception Score**: > 2.0 (higher is better)
- **Visual Quality**: High-resolution, realistic capsule defects
- **Diversity**: Multiple types of defects generated

## 🗂️ Project Structure

```
capsule_defect_generation/
├── data/
│   ├── raw/                    # Raw downloaded datasets
│   ├── processed/             # Preprocessed and split data
│   └── augmented/             # Augmented training data
├── experiments/
│   ├── checkpoints/           # Saved model checkpoints
│   ├── samples/               # Generated samples during training
│   ├── results/               # Final evaluation results
│   └── logs/                  # Training logs
├── config.yaml                # Configuration file
├── requirements.txt           # Python dependencies
├── quick_start.py            # Quick start script
└── README.md                 # This file
```

## 🔧 Configuration

Edit `config.yaml` to customize:

```yaml
data:
  image_size: 128              # Output image size
  batch_size: 32               # Training batch size
  augmentation_multiplier: 5   # Data augmentation factor

model:
  latent_dim: 100              # Noise vector dimension
  num_classes: 6               # Number of defect types
  lr: 0.0002                   # Learning rate

training:
  epochs: 200                  # Number of training epochs
  save_interval: 20            # Checkpoint save interval
  eval_interval: 50            # Evaluation interval
```

## 📈 Defect Types Generated

1. **Normal** - Clean, undamaged capsules
2. **Broken** - Capsules with cracks or breaks
3. **Crushed** - Deformed/crushed capsules
4. **Improperly Closed** - Capsules with separation gaps
5. **Dented** - Capsules with surface dents
6. **Color Defect** - Capsules with discoloration

## 🎯 Usage for Training Detection Models

The generated synthetic data can be used to:
1. **Augment small datasets** - Increase training data size
2. **Balance class distributions** - Generate more samples of rare defects
3. **Create test scenarios** - Generate specific defect combinations
4. **Improve model generalization** - Add variety to training data

## 📋 Requirements

### Hardware
- **GPU**: NVIDIA GPU with CUDA support (recommended)
- **RAM**: 8GB+ system RAM
- **Storage**: 10GB+ free space

### Software
- Python 3.8+
- CUDA 11.0+ (for GPU acceleration)
- All dependencies in `requirements.txt`

## 🔍 Monitoring Training

### Using Weights & Biases (Optional)
1. Install: `pip install wandb`
2. Enable in config: `wandb.enabled: true`
3. Set project name: `wandb.project: "your-project"`

### Manual Monitoring
- Check `experiments/logs/` for training logs
- View samples in `experiments/samples/`
- Monitor loss curves in generated plots

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce `batch_size` in config
   - Reduce `image_size` to 64 or 96

2. **Poor Quality Results**
   - Increase training epochs
   - Check data quality and preprocessing
   - Adjust learning rates

3. **Mode Collapse**
   - Try different GAN variants (WGAN-GP)
   - Adjust discriminator/generator balance
   - Use spectral normalization

### Getting Help
- Check training logs for error messages
- Ensure all dependencies are correctly installed
- Verify data directory structure

## 📚 References

- [DCGAN Paper](https://arxiv.org/abs/1511.06434)
- [GAN Training Tips](https://github.com/soumith/ganhacks)
- [Roboflow Datasets](https://universe.roboflow.com/)

## 📄 License

This project is for educational and research purposes. Please respect dataset licenses and usage terms.
EOF

echo "✅ Setup completed successfully!"
echo ""
echo "📁 Project structure created in: $(pwd)"
echo ""
echo "🚀 Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Copy the Python scripts (data_preparation_script.py, dcgan_capsule_implementation.py, evaluation_metrics_script.py, complete_training_pipeline.py) to this directory"
echo "3. Run: python3 quick_start.py"
echo ""
echo "📖 Read README.md for detailed instructions"

# Make the script executable
chmod +x quick_start.py

echo ""
echo "✨ Ready to generate synthetic capsule defect data!"