import requests
import os

# Try different path variations
BASE_URLS = [
    "https://huggingface.co/rocca/lyra-v2-soundstream/resolve/main/tflite/",
    "https://huggingface.co/rocca/lyra-v2-soundstream/resolve/main/",
    "https://github.com/google/lyra/raw/main/model_coeffs/" # Speculative
]

MODELS = [
    "soundstream_encoder.tflite",
    "soundstream_decoder.tflite",
    "lyragan.tflite"
]

OUTPUT_DIR = "evaluation/models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

for model_name in MODELS:
    path = os.path.join(OUTPUT_DIR, model_name)
    if os.path.exists(path):
        print(f"Skipping {model_name}, already exists.")
        continue
    
    success = False
    for base_url in BASE_URLS:
        url = base_url + model_name
        print(f"Trying {url}...")
        try:
            response = requests.get(url, stream=True)
            if response.status_code == 200:
                with open(path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                print(f"Downloaded {model_name} from {url}.")
                success = True
                break
            else:
                print(f"Failed {url}: {response.status_code}")
        except Exception as e:
            print(f"Error {url}: {e}")
    
    if not success:
        print(f"Could not download {model_name} from any source.")
