"""
Download Vosk Medium Model (329MB)
Better balance between accuracy and size
"""

import os
import sys
import urllib.request
import zipfile
from pathlib import Path

def download_vosk_medium():
    """Download Vosk medium model (329MB) - good balance"""
    print("\n" + "="*70)
    print("DOWNLOADING VOSK MEDIUM MODEL")
    print("="*70)
    
    print("\nModel: vosk-model-en-us-0.42-gigaspeech")
    print("Size: 329MB (compressed)")
    print("Accuracy: Much better than small (40MB)")
    print("RAM: ~500MB in memory")
    
    print("\nBenefits:")
    print("  ✓ 5-10x better accuracy than small model")
    print("  ✓ Better handling of accents and background noise")
    print("  ✓ More vocabulary coverage")
    print("  ✓ Good balance between size and accuracy")
    
    print("\nComparison:")
    print("  Small:  40MB   - Basic accuracy")
    print("  Medium: 329MB  - Good accuracy ⭐ (Recommended)")
    print("  Large:  1.8GB  - Best accuracy (if you have RAM)")
    
    response = input("\nDownload Vosk medium model? (y/n): ").lower().strip()
    if response != 'y':
        print("Cancelled.")
        return False
    
    # Download URL
    url = "https://alphacephei.com/vosk/models/vosk-model-en-us-0.42-gigaspeech.zip"
    zip_path = "models/vosk-model-en-us-0.42-gigaspeech.zip"
    extract_path = "models/"
    
    # Create directory
    Path(extract_path).mkdir(parents=True, exist_ok=True)
    
    print(f"\nDownloading from: {url}")
    print(f"Saving to: {zip_path}")
    print("This will take a few minutes...")
    
    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        percent = min(100, (downloaded / total_size) * 100)
        bar_length = 40
        filled = int(bar_length * downloaded / total_size)
        bar = '=' * filled + '-' * (bar_length - filled)
        downloaded_mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        sys.stdout.write(f'\r[{bar}] {percent:.1f}% ({downloaded_mb:.1f}MB / {total_mb:.1f}MB)')
        sys.stdout.flush()
    
    try:
        # Download
        print("\nDownloading...")
        urllib.request.urlretrieve(url, zip_path, progress)
        print("\n✓ Download complete!")
        
        # Extract
        print("\nExtracting...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                # Get total size for progress
                total_size = sum(info.file_size for info in zip_ref.filelist)
                extracted_size = 0
                
                for info in zip_ref.filelist:
                    zip_ref.extract(info, extract_path)
                    extracted_size += info.file_size
                    percent = (extracted_size / total_size) * 100
                    sys.stdout.write(f'\rExtracting... {percent:.1f}%')
                    sys.stdout.flush()
                
            print("\n✓ Extraction complete!")
            
            # Remove zip file to save space
            os.remove(zip_path)
            print("✓ Cleaned up zip file")
            
            # Verify extraction
            model_path = Path("models/vosk-model-en-us-0.42-gigaspeech")
            if model_path.exists():
                print(f"\n✅ Vosk medium model installed successfully!")
                print(f"Location: {model_path.absolute()}")
                
                print("\n" + "="*70)
                print("CONFIGURATION UPDATE REQUIRED")
                print("="*70)
                print("\nUpdate your config.yaml file:")
                print("\nstt:")
                print("  vosk:")
                print("    model_path: models/vosk-model-en-us-0.42-gigaspeech")
                
                print("\n" + "="*70)
                print("Then restart the application to use the new model!")
                return True
            else:
                print("\n✗ Model directory not found after extraction")
                return False
                
        except Exception as e:
            print(f"\n✗ Extraction failed: {e}")
            return False
            
    except KeyboardInterrupt:
        print("\n\n✗ Download cancelled by user")
        if os.path.exists(zip_path):
            os.remove(zip_path)
        return False
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        return False


if __name__ == "__main__":
    try:
        success = download_vosk_medium()
        if success:
            print("\n🎉 Setup complete! Don't forget to update config.yaml")
        else:
            print("\n❌ Setup failed or cancelled")
    except KeyboardInterrupt:
        print("\n\nCancelled by user")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
