# Daylily AI Avatar - Windows Setup Script
# Run this script in PowerShell as Administrator for best results

Write-Host "Setting up Daylily AI Avatar development environment on Windows..." -ForegroundColor Green

# Check if conda is installed
try {
    $condaVersion = conda --version
    Write-Host "Found conda: $condaVersion" -ForegroundColor Green
} catch {
    Write-Error "conda not found. Please install Anaconda or Miniconda first."
    Write-Host "Download from: https://docs.conda.io/en/latest/miniconda.html" -ForegroundColor Yellow
    exit 1
}

# Create conda environment
Write-Host "Creating conda environment 'daylily-dev'..." -ForegroundColor Yellow
try {
    conda env create -f environment.yml
} catch {
    Write-Warning "Environment might already exist. Continuing..."
}

# Activate environment
Write-Host "Activating environment..." -ForegroundColor Yellow
conda activate daylily-dev

# Install PyTorch with CUDA 12.9 support
Write-Host "Installing PyTorch with CUDA 12.9 support..." -ForegroundColor Yellow
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu129

# Install other requirements
Write-Host "Installing additional requirements..." -ForegroundColor Yellow
pip install -r requirements.txt

# Verify CUDA availability
Write-Host "Verifying CUDA setup..." -ForegroundColor Yellow
python -c @"
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU device: {torch.cuda.get_device_name(0)}')
    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
else:
    print('CUDA not available - CPU mode only')
"@

Write-Host "Environment setup complete!" -ForegroundColor Green
Write-Host "To activate the environment, run: conda activate daylily-dev" -ForegroundColor Cyan

# Set execution policy for scripts (optional)
Write-Host "`nOptional: Setting execution policy for PowerShell scripts..." -ForegroundColor Yellow
try {
    Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser -Force
    Write-Host "Execution policy updated successfully." -ForegroundColor Green
} catch {
    Write-Warning "Could not update execution policy. You may need to run as Administrator."
}
