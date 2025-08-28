#!/bin/bash
set -e

echo "Setting up Daylily AI Avatar development environment..."

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo "Error: conda not found. Please install Anaconda or Miniconda first."
    exit 1
fi

# Create conda environment
echo "Creating conda environment 'daylily-dev'..."
conda env create -f environment.yml

# Activate environment
echo "Activating environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate daylily-dev

# Install PyTorch with CUDA 12.9 support
echo "Installing PyTorch with CUDA 12.9 support..."
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu129

# Install other requirements
echo "Installing additional requirements..."
pip install -r requirements.txt

# Verify CUDA availability
echo "Verifying CUDA setup..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU device: {torch.cuda.get_device_name(0)}')
    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
else:
    print('CUDA not available - CPU mode only')
"

echo "Environment setup complete!"
echo "To activate the environment, run: conda activate daylily-dev"
