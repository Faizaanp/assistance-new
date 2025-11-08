"""
Model Upgrade Helper - Download better models for improved accuracy
Run this to upgrade from small models to medium/large models
"""

import os
import sys
import urllib.request
import zipfile
from pathlib import Path

def download_file(url, dest_path, desc="Downloading"):
    """Download file with progress"""
    print(f"\n{desc}...")
    print(f"URL: {url}")
    print(f"Destination: {dest_path}")
    
    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        percent = min(100, (downloaded / total_size) * 100)
        bar_length = 40
        filled = int(bar_length * downloaded / total_size)
        bar = '=' * filled + '-' * (bar_length - filled)
        sys.stdout.write(f'\r[{bar}] {percent:.1f}% ({downloaded/(1024*1024):.1f}MB / {total_size/(1024*1024):.1f}MB)')
        sys.stdout.flush()
    
    try:
        urllib.request.urlretrieve(url, dest_path, progress)
        print(f"\n✓ Downloaded successfully")
        return True
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        return False


def upgrade_vosk_model():
    """Upgrade Vosk from small (40MB) to medium (1.8GB) for much better accuracy"""
    print("\n" + "="*70)
    print("VOSK MODEL UPGRADE")
    print("="*70)
    print("\nCurrent: vosk-model-small-en-us-0.15 (40MB)")
    print("Upgrade: vosk-model-en-us-0.22 (1.8GB)")
    print("\nBenefits:")
    print("  - Much better speech recognition accuracy")
    print("  - Better handling of accents and background noise")
    print("  - More vocabulary coverage")
    print("\nRAM Impact: +1.8GB")
    
    response = input("\nUpgrade Vosk model? (y/n): ").lower().strip()
    if response != 'y':
        print("Skipped.")
        return
    
    # Download URL
    url = "https://alphacephei.com/vosk/models/vosk-model-en-us-0.22.zip"
    zip_path = "models/vosk-model-en-us-0.22.zip"
    extract_path = "models/"
    
    # Create directory
    Path(extract_path).mkdir(parents=True, exist_ok=True)
    
    # Download
    if download_file(url, zip_path, "Downloading Vosk model (1.8GB)"):
        print("\nExtracting...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_path)
            print("✓ Extracted successfully")
            
            # Remove zip file
            os.remove(zip_path)
            print("✓ Cleanup complete")
            
            print("\n✅ Vosk model upgraded!")
            print("Update config.yaml:")
            print("  stt:")
            print("    vosk:")
            print("      model_path: models/vosk-model-en-us-0.22")
            
        except Exception as e:
            print(f"✗ Extraction failed: {e}")


def upgrade_spacy_model():
    """Upgrade spaCy from small (12MB) to medium (43MB) for better NLP"""
    print("\n" + "="*70)
    print("SPACY MODEL UPGRADE")
    print("="*70)
    print("\nCurrent: en_core_web_sm (12MB)")
    print("Upgrade: en_core_web_md (43MB)")
    print("\nBenefits:")
    print("  - Better intent recognition")
    print("  - More accurate entity extraction")
    print("  - Better understanding of complex commands")
    print("\nRAM Impact: +31MB")
    
    response = input("\nUpgrade spaCy model? (y/n): ").lower().strip()
    if response != 'y':
        print("Skipped.")
        return
    
    print("\nInstalling spaCy medium model...")
    os.system("python -m spacy download en_core_web_md")
    
    print("\n✅ spaCy model upgraded!")
    print("Update config.yaml:")
    print("  nlp:")
    print("    model: en_core_web_md")


def show_current_usage():
    """Show current model sizes and RAM usage"""
    print("\n" + "="*70)
    print("CURRENT MODEL SIZES")
    print("="*70)
    
    models = {
        "Vosk STT": ("models/vosk-model-small-en-us-0.15", "~40 MB"),
        "spaCy NLP": ("venv/Lib/site-packages/en_core_web_sm", "~12 MB"),
        "YOLOv8 Nano": ("yolov8n.pt", "~6 MB"),
        "PaddleOCR": ("Built-in models", "~10 MB"),
    }
    
    print("\nCurrent models:")
    total_approx = 0
    for name, (path, size) in models.items():
        status = "✓ Found" if Path(path).exists() or "Built-in" in path else "✗ Not found"
        print(f"  {name:20} {size:>10}  {status}")
        if "MB" in size:
            total_approx += int(size.split()[1])
    
    print(f"\nApproximate total: ~{total_approx} MB")
    print(f"Available RAM: 3000 MB")
    print(f"Free for upgrades: ~{3000 - total_approx - 500} MB")


def main():
    """Main upgrade menu"""
    print("\n" + "="*70)
    print("MODEL UPGRADE HELPER - Improve Accuracy with Better Models")
    print("="*70)
    
    show_current_usage()
    
    print("\n\nRecommended upgrades for 3GB RAM system:")
    print("\n1. ⭐ Vosk Model (HIGHLY RECOMMENDED)")
    print("   - Current: 40MB (small)")
    print("   - Upgrade: 1.8GB (medium)")
    print("   - Impact: Much better speech recognition")
    
    print("\n2. ⭐ spaCy Model (RECOMMENDED)")
    print("   - Current: 12MB (small)")
    print("   - Upgrade: 43MB (medium)")
    print("   - Impact: Better intent recognition")
    
    print("\n3. Keep YOLOv8 Nano")
    print("   - Current: 6MB (nano)")
    print("   - Already optimized for speed")
    
    print("\n4. Keep PaddleOCR")
    print("   - Already good accuracy")
    
    print("\n" + "="*70)
    
    # Upgrade options
    upgrade_vosk_model()
    upgrade_spacy_model()
    
    print("\n" + "="*70)
    print("UPGRADE COMPLETE!")
    print("="*70)
    print("\nRestart the application for changes to take effect.")
    print("Make sure to update config.yaml with new model paths.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nUpgrade cancelled.")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
