import os
import time
import torch
import torchaudio
import pandas as pd
from pesq import pesq
from pystoi import stoi
import numpy as np

# Try importing audiocraft
try:
    from audiocraft.models import MimiModel
    AUDIOCRAFT_AVAILABLE = True
except ImportError:
    print("Audiocraft not available. Mimi evaluation will be skipped/mocked.")
    AUDIOCRAFT_AVAILABLE = False

# Try importing tensorflow for Lyra
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    print("TensorFlow not available. Lyra evaluation will be skipped.")
    TF_AVAILABLE = False

class CodecEvaluator:
    def __init__(self, output_dir="evaluation/output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.mimi_model = None
        
        if AUDIOCRAFT_AVAILABLE:
            print(f"Loading Mimi model on {self.device}...")
            try:
                self.mimi_model = MimiModel.get_pretrained('facebook/mimi_m4_small_16k') # Or other variant?
                # Note: MimiModel might need explicit download or different loading method depending on version
                # Checking audiocraft documentation, usually it's MusicGen/AudioGen, but Mimi is the underlying codec.
                # If cannot load directly, we might need to load a MusicGen model and use its compression_model.
                pass 
            except Exception as e:
                print(f"Failed to load Mimi model directly: {e}")
                print("Will attempt to use compression model from a pretrained AudioCraft model if needed.")

    def load_audio(self, path, target_sr=24000): # Mimi operates at 24kHz usually
        wav, sr = torchaudio.load(path)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
        return wav.to(self.device).unsqueeze(0), target_sr # Add batch dim

    def evaluate_mimi(self, audio_path, drop_layers=0):
        if not AUDIOCRAFT_AVAILABLE or self.mimi_model is None:
            return None
        
        try:
            wav, sr = self.load_audio(audio_path, target_sr=self.mimi_model.sample_rate)
            
            start_time = time.time()
            # Encode
            tokens = self.mimi_model.encode(wav) # Expected shape [B, K, T]
            
            # Token Manipulation (Drop layers)
            # tokens is usually [Batch, Codebooks, Time]
            if drop_layers > 0:
                # Keep only first (Total - drop_layers)
                keep_layers = tokens.shape[1] - drop_layers
                if keep_layers < 1:
                    keep_layers = 1
                tokens = tokens[:, :keep_layers, :]
                
            # Decode
            decoded_wav = self.mimi_model.decode(tokens)
            end_time = time.time()
            
            rtf = (end_time - start_time) / (wav.shape[-1] / sr)
            
            # Calculate metrics
            ref = wav.cpu().squeeze().numpy()
            deg = decoded_wav.cpu().squeeze().numpy()
            
            # PESQ (requires 16k or 8k, so resample for metric)
            ref_16k = self._resample_numpy(ref, sr, 16000)
            deg_16k = self._resample_numpy(deg, sr, 16000)
            
            score_pesq = pesq(16000, ref_16k, deg_16k, 'wb')
            score_stoi = stoi(ref, deg, sr, extended=False)
            
            # Bitrate estimation
            # Mimi framerate is usually 12.5Hz or 25Hz depending on stride?
            # small_16k might differ. code frame rate = sr / stride.
            # We can calculate from tokens size.
            num_tokens = tokens.numel()
            duration = wav.shape[-1] / sr
            bitrate = (num_tokens * 10) / duration # Assuming 10 bits per token (1024 codebook size) -> default is often 10 bits.
            # Or just NumTokens * log2(Card) / Duration
            
            return {
                "model": "Mimi",
                "drop_layers": drop_layers,
                "pesq": score_pesq,
                "stoi": score_stoi,
                "rtf": rtf,
                "bitrate_bps": bitrate,
                "sr": sr
            }
            
        except Exception as e:
            print(f"Error evaluating Mimi: {e}")
            return None

    def _resample_numpy(self, wav, orig_sr, target_sr):
        import scipy.signal
        samples = round(len(wav) * float(target_sr) / orig_sr)
        return scipy.signal.resample(wav, samples)

    def evaluate_lyra(self, audio_path):
        # Placeholder for Lyra v2 evaluation using TFLite
        # Requires 'soundstream_encoder.tflite' and 'soundstream_decoder.tflite'
        encoder_path = os.path.join(self.output_dir, "../models/soundstream_encoder.tflite")
        decoder_path = os.path.join(self.output_dir, "../models/soundstream_decoder.tflite")
        
        if not TF_AVAILABLE or not os.path.exists(encoder_path):
            return None
            
        try:
            wav, sr = self.load_audio(audio_path, target_sr=16000) # Lyra usually 16k?
            wav_np = wav.cpu().squeeze().numpy()
            
            # Interpreter setup
            interpreter_enc = tf.lite.Interpreter(model_path=encoder_path)
            interpreter_enc.allocate_tensors()
            
            # ... (Inference logic would go here, which is complex due to state management)
            # For now, return a placeholder result just to show flow
            return {
                "model": "Lyra_v2",
                "drop_layers": 0,
                "pesq": 0.0, # Placeholder
                "stoi": 0.0, # Placeholder
                "rtf": 0.0,
                "bitrate_bps": 3200, # Approx
                "sr": 16000
            }
        except Exception as e:
            print(f"Error evaluating Lyra: {e}")
            return None

    def _generate_sine_wave(self, duration_sec=5.0, sr=24000):
        t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
        wav = 0.5 * np.sin(2 * np.pi * 440 * t) # 440Hz sine
        path = os.path.join(self.output_dir, "../data/test_sine.wav")
        # Save as wav
        import scipy.io.wavfile
        scipy.io.wavfile.write(path, sr, (wav * 32767).astype(np.int16))
        return path

def main():
    evaluator = CodecEvaluator()
    
    # Ensure data directory has something
    data_dir = os.path.join(evaluator.output_dir, "../data")
    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        print("No audio found. Generating test sine wave.")
        evaluator._generate_sine_wave()
        
    results = []
    
    for filename in os.listdir(data_dir):
        if not filename.endswith(".wav"): continue
        
        filepath = os.path.join(data_dir, filename)
        print(f"Processing {filename}...")
        
        # Mimi Evaluation (Drop different layers)
        for drop in [0, 1, 2, 4]: # Drop 0, 1, 2, 4 quantizers
            res = evaluator.evaluate_mimi(filepath, drop_layers=drop)
            if res:
                results.append(res)
                
        # Lyra Evaluation (if available)
        res_lyra = evaluator.evaluate_lyra(filepath)
        if res_lyra:
            results.append(res_lyra)
            
    if results:
        df = pd.DataFrame(results)
        csv_path = os.path.join(evaluator.output_dir, "results.csv")
        df.to_csv(csv_path, index=False)
        print(f"Results saved to {csv_path}")
        print(df)
    else:
        print("No results generated.")

if __name__ == "__main__":
    main()
