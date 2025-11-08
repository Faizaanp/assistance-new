# PowerShell script to setup virtual environment for Blind Assistant
Write-Host "🚀 Setting up Blind Assistant Virtual Environment..." -ForegroundColor Green

# Check Python version
$pythonVersion = python --version
Write-Host "Python version: $pythonVersion" -ForegroundColor Cyan

# Create virtual environment
Write-Host "`n📦 Creating virtual environment..." -ForegroundColor Yellow
python -m venv venv

# Activate virtual environment
Write-Host "`n🔌 Activating virtual environment..." -ForegroundColor Yellow
& ".\venv\Scripts\Activate.ps1"

# Upgrade pip
Write-Host "`n⬆️  Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# Install PyTorch first (important for CPU vs CUDA)
Write-Host "`n🔥 Installing PyTorch..." -ForegroundColor Yellow
# CPU-only version (lighter for Pi 4)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install requirements
Write-Host "`n📚 Installing requirements..." -ForegroundColor Yellow
pip install -r requirements.txt

# Download spaCy models
Write-Host "`n🧠 Downloading spaCy models..." -ForegroundColor Yellow
python -m spacy download en_core_web_sm

# Create necessary directories
Write-Host "`n📁 Creating project directories..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path "config" | Out-Null
New-Item -ItemType Directory -Force -Path "data" | Out-Null
New-Item -ItemType Directory -Force -Path "cache" | Out-Null
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "models" | Out-Null

# Create .env file if it doesn't exist
if (!(Test-Path ".env")) {
    Write-Host "`n🔐 Creating .env file..." -ForegroundColor Yellow
    $envContent = @"
# API Keys (Optional - Free tiers don't need keys)
ROBOFLOW_API_KEY=
OCR_SPACE_API_KEY=
HUGGINGFACE_TOKEN=

# IP Webcam URLs
IPCAM_VIDEO_URL=http://192.168.1.100:8080/video
IPCAM_AUDIO_URL=http://192.168.1.100:8080/audio.wav

# System Settings
MAX_RAM_MB=3000
ENABLE_GPU=false
LOG_LEVEL=INFO
"@
    $envContent | Out-File -FilePath ".env" -Encoding UTF8
}

Write-Host "`n✅ Setup complete!" -ForegroundColor Green
Write-Host "`nNext steps:" -ForegroundColor Cyan
Write-Host "1. Edit .env file with your IP webcam URLs" -ForegroundColor White
Write-Host "2. Run: python main.py" -ForegroundColor White
Write-Host "`nTo activate venv in future: .\venv\Scripts\Activate.ps1" -ForegroundColor Yellow
