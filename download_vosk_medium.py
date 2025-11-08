"""
Download Vosk Medium Model (1.8GB)
Better accuracy - vosk-model-en-us-0.22
"""

import os
import sys
import urllib.request
import zipfile
from pathlib import Path

def download_vosk_medium():
    """Download Vosk 0.22 model (1.8GB) - much better accuracy"""
    print("\n" + "="*70)
    print("DOWNLOADING VOSK MODEL 0.22 (RECOMMENDED)")
    print("="*70)
    
    print("\nModel: vosk-model-en-us-0.22")
    print("Size: 1.8GB (compressed)")
    print("Accuracy: BEST for English US")
    print("RAM: ~1.5GB in memory")
    
    print("\nBenefits:")
    print("  ✓ Much better accuracy than small/gigaspeech")
    print("  ✓ Better handling of accents and background noise")
    print("  ✓ Extensive vocabulary coverage")
    print("  ✓ Best for voice commands")
    
    print("\nScores:")
    print("  LibriSpeech: 5.69")
    print("  Tedlium:     6.05")
    print("  Callcenter:  29.78")
    
    response = input("\nDownload Vosk 0.22 model? (y/n): ").lower().strip()
    if response != 'y':
        print("Cancelled.")
        return False
    
    # Download URL
    url = "https://alphacephei.com/vosk/models/vosk-model-en-us-0.22.zip"
    zip_path = "models/vosk-model-en-us-0.22.zip"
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
            model_path = Path("models/vosk-model-en-us-0.22")
            if model_path.exists():
                print(f"\n✅ Vosk 0.22 model installed successfully!")
                print(f"Location: {model_path.absolute()}")
                
                print("\n" + "="*70)
                print("CONFIGURATION UPDATE REQUIRED")
                print("="*70)
                print("\nUpdate your config.yaml file:")
                print("\nstt:")
                print("  vosk:")
                print("    model_path: models/vosk-model-en-us-0.22")
                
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
