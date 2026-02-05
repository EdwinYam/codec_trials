"""
Offline Trial Script - Audio Codec Evaluation (Mimi vs Lyra v2)

This script evaluates neural audio codecs by:
1. Encoding audio to tokens
2. Optionally dropping less important tokens (higher RVQ layers)
3. Decoding back to audio
4. Computing quality metrics (PESQ, STOI)
"""

import os
import time
import torch
import torchaudio
import pandas as pd
import numpy as np
from pathlib import Path

# Try importing metrics
try:
    from pesq import pesq
    PESQ_AVAILABLE = True
except ImportError:
    print("PESQ not available. Install with: pip install pesq")
    PESQ_AVAILABLE = False

try:
    from pystoi import stoi
    STOI_AVAILABLE = True
except ImportError:
    print("STOI not available. Install with: pip install pystoi")
    STOI_AVAILABLE = False

# Try importing transformers for Mimi
try:
    from transformers import MimiModel, AutoFeatureExtractor
    MIMI_AVAILABLE = True
except ImportError:
    print("Transformers Mimi not available. Install with: pip install transformers")
    MIMI_AVAILABLE = False

# Try importing tensorflow for Lyra
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    print("TensorFlow not available. Lyra evaluation will be skipped.")
    TF_AVAILABLE = False


class MimiCodec:
    """Wrapper for Mimi codec using HuggingFace Transformers."""
    
    def __init__(self, device="cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = None
        self.feature_extractor = None
        self.sample_rate = 24000  # Mimi operates at 24kHz
        
        if MIMI_AVAILABLE:
            print(f"Loading Mimi model on {self.device}...")
            try:
                self.model = MimiModel.from_pretrained("kyutai/mimi").to(self.device)
                self.feature_extractor = AutoFeatureExtractor.from_pretrained("kyutai/mimi")
                self.model.eval()
                print("Mimi model loaded successfully.")
            except Exception as e:
                print(f"Failed to load Mimi model: {e}")
                self.model = None
    
    def encode(self, audio_waveform, sample_rate):
        """Encode audio to tokens.
        
        Args:
            audio_waveform: torch.Tensor of shape [channels, samples] or [samples]
            sample_rate: int, sample rate of input audio
            
        Returns:
            torch.Tensor of shape [batch, num_codebooks, num_frames]
        """
        if self.model is None:
            return None
            
        # Resample if needed
        if sample_rate != self.sample_rate:
            audio_waveform = torchaudio.functional.resample(
                audio_waveform, sample_rate, self.sample_rate
            )
        
        # Ensure mono and add batch dimension
        if audio_waveform.dim() == 1:
            audio_waveform = audio_waveform.unsqueeze(0)
        if audio_waveform.dim() == 2:
            audio_waveform = audio_waveform.unsqueeze(0)  # [1, channels, samples]
            
        audio_waveform = audio_waveform.to(self.device)
        
        with torch.no_grad():
            encoder_outputs = self.model.encode(audio_waveform)
            audio_codes = encoder_outputs.audio_codes  # [batch, num_codebooks, frames]
            
        return audio_codes
    
    def decode(self, audio_codes):
        """Decode tokens back to audio.
        
        Args:
            audio_codes: torch.Tensor of shape [batch, num_codebooks, num_frames]
            
        Returns:
            torch.Tensor of shape [batch, channels, samples]
        """
        if self.model is None:
            return None
            
        with torch.no_grad():
            audio_values = self.model.decode(audio_codes).audio_values
            
        return audio_values
    
    def get_model_info(self):
        """Get model size and parameter count."""
        if self.model is None:
            return {}
            
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        # Estimate memory (rough)
        param_size_mb = total_params * 4 / (1024 * 1024)  # Assuming float32
        
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "estimated_size_mb": param_size_mb,
            "num_codebooks": getattr(self.model.config, 'num_quantizers', 8)
        }


class LyraCodec:
    """Placeholder for Lyra v2 codec using TFLite."""
    
    def __init__(self, model_dir="evaluation/models"):
        self.encoder_path = os.path.join(model_dir, "soundstream_encoder.tflite")
        self.decoder_path = os.path.join(model_dir, "soundstream_decoder.tflite")
        self.sample_rate = 16000  # Lyra operates at 16kHz
        self.available = False
        
        if TF_AVAILABLE:
            if os.path.exists(self.encoder_path) and os.path.exists(self.decoder_path):
                try:
                    self.encoder = tf.lite.Interpreter(model_path=self.encoder_path)
                    self.decoder = tf.lite.Interpreter(model_path=self.decoder_path)
                    self.encoder.allocate_tensors()
                    self.decoder.allocate_tensors()
                    self.available = True
                    print("Lyra TFLite models loaded.")
                except Exception as e:
                    print(f"Failed to load Lyra models: {e}")
            else:
                print("Lyra TFLite models not found. Download them to evaluation/models/")
    
    def encode(self, audio_waveform, sample_rate):
        """Placeholder encode - returns None if models not available."""
        if not self.available:
            return None
        # TFLite inference would go here
        return None
    
    def decode(self, audio_codes):
        """Placeholder decode."""
        if not self.available:
            return None
        return None
    
    def get_model_info(self):
        """Get model info from TFLite files."""
        info = {
            "bitrate_bps": 3200,  # Lyra v2 default
            "sample_rate": self.sample_rate
        }
        
        if os.path.exists(self.encoder_path):
            info["encoder_size_mb"] = os.path.getsize(self.encoder_path) / (1024 * 1024)
        if os.path.exists(self.decoder_path):
            info["decoder_size_mb"] = os.path.getsize(self.decoder_path) / (1024 * 1024)
            
        return info


def load_audio(path, target_sr=None):
    """Load audio file and optionally resample."""
    import scipy.io.wavfile
    import scipy.signal
    
    sr, wav = scipy.io.wavfile.read(path)
    
    # Convert to float tensor
    if wav.dtype == np.int16:
        wav = wav.astype(np.float32) / 32768.0
    elif wav.dtype == np.int32:
        wav = wav.astype(np.float32) / 2147483648.0
    elif wav.dtype == np.float32:
        pass
    else:
        wav = wav.astype(np.float32)
    
    # Convert to torch tensor
    wav = torch.from_numpy(wav)
    
    # Ensure [channels, samples] format
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    elif wav.dim() == 2 and wav.shape[1] == 2:  # [samples, channels]
        wav = wav.T  # -> [channels, samples]
    
    # Resample if needed
    if target_sr and sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr
    
    return wav, sr


def calculate_metrics(reference, degraded, sample_rate):
    """Calculate audio quality metrics."""
    results = {}
    
    # Ensure 1D arrays
    ref = reference.squeeze().cpu().numpy() if torch.is_tensor(reference) else reference.squeeze()
    deg = degraded.squeeze().cpu().numpy() if torch.is_tensor(degraded) else degraded.squeeze()
    
    # Ensure same length
    min_len = min(len(ref), len(deg))
    ref = ref[:min_len]
    deg = deg[:min_len]
    
    # PESQ (requires 16kHz or 8kHz)
    if PESQ_AVAILABLE:
        try:
            import scipy.signal
            if sample_rate != 16000:
                ref_16k = scipy.signal.resample(ref, int(len(ref) * 16000 / sample_rate))
                deg_16k = scipy.signal.resample(deg, int(len(deg) * 16000 / sample_rate))
            else:
                ref_16k, deg_16k = ref, deg
            results["pesq"] = pesq(16000, ref_16k, deg_16k, 'wb')
        except Exception as e:
            results["pesq"] = None
            print(f"PESQ error: {e}")
    
    # STOI
    if STOI_AVAILABLE:
        try:
            results["stoi"] = stoi(ref, deg, sample_rate, extended=False)
        except Exception as e:
            results["stoi"] = None
            print(f"STOI error: {e}")
    
    return results


def drop_codebook_layers(audio_codes, layers_to_drop):
    """Drop higher RVQ layers (considered less important for semantic content).
    
    Args:
        audio_codes: torch.Tensor of shape [batch, num_codebooks, frames]
        layers_to_drop: int, number of layers to drop from the end
        
    Returns:
        Modified audio_codes with dropped layers zeroed out
    """
    if layers_to_drop <= 0:
        return audio_codes
        
    codes = audio_codes.clone()
    num_codebooks = codes.shape[1]
    keep_layers = max(1, num_codebooks - layers_to_drop)
    
    # Zero out the dropped layers
    codes[:, keep_layers:, :] = 0
    
    return codes


def generate_test_audio(output_path, duration_sec=3.0, sample_rate=24000):
    """Generate a test audio file with speech-like signal."""
    import scipy.io.wavfile
    
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    
    # Mix of frequencies to simulate speech
    signal = (
        0.3 * np.sin(2 * np.pi * 200 * t) +  # Low fundamental
        0.2 * np.sin(2 * np.pi * 400 * t) +  # Formant-like
        0.1 * np.sin(2 * np.pi * 800 * t) +
        0.05 * np.random.randn(len(t))  # Noise
    )
    
    # Apply envelope
    envelope = np.exp(-t * 0.5) * (1 - np.exp(-t * 10))
    signal = signal * envelope
    signal = signal / np.max(np.abs(signal)) * 0.8
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    scipy.io.wavfile.write(output_path, sample_rate, (signal * 32767).astype(np.int16))
    return output_path


def evaluate_codec(codec, audio_path, codec_name, drop_layers_list=[0]):
    """Evaluate a codec with various layer dropping configurations."""
    results = []
    
    # Load audio
    wav, sr = load_audio(audio_path, target_sr=codec.sample_rate if hasattr(codec, 'sample_rate') else None)
    
    for drop_layers in drop_layers_list:
        print(f"  Evaluating {codec_name} with {drop_layers} layers dropped...")
        
        start_time = time.time()
        
        # Encode
        audio_codes = codec.encode(wav, sr)
        if audio_codes is None:
            continue
            
        # Drop layers
        modified_codes = drop_codebook_layers(audio_codes, drop_layers)
        
        # Decode
        decoded_wav = codec.decode(modified_codes)
        if decoded_wav is None:
            continue
            
        end_time = time.time()
        
        # Calculate RTF (Real-Time Factor)
        audio_duration = wav.shape[-1] / codec.sample_rate
        processing_time = end_time - start_time
        rtf = processing_time / audio_duration
        
        # Calculate metrics
        metrics = calculate_metrics(wav, decoded_wav, codec.sample_rate)
        
        # Calculate bitrate
        num_tokens = audio_codes.numel()
        bits_per_token = 10  # Assuming 1024 codebook size
        bitrate = (num_tokens * bits_per_token) / audio_duration
        
        result = {
            "codec": codec_name,
            "drop_layers": drop_layers,
            "rtf": rtf,
            "bitrate_bps": bitrate,
            "audio_file": os.path.basename(audio_path),
            **metrics
        }
        results.append(result)
        
    return results


def main():
    print("=" * 60)
    print("Audio Codec Evaluation - Offline Trial")
    print("=" * 60)
    
    # Setup directories
    data_dir = Path("evaluation/data")
    output_dir = Path("evaluation/output")
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate test audio if no files exist
    audio_files = list(data_dir.glob("*.wav"))
    if not audio_files:
        print("No audio files found. Generating test audio...")
        test_path = str(data_dir / "test_signal.wav")
        generate_test_audio(test_path)
        audio_files = [Path(test_path)]
    
    # Initialize codecs
    mimi = MimiCodec()
    lyra = LyraCodec()
    
    # Print model info
    print("\n--- Model Information ---")
    if mimi.model:
        info = mimi.get_model_info()
        print(f"Mimi: {info.get('total_params', 0):,} params, ~{info.get('estimated_size_mb', 0):.1f} MB")
        print(f"       {info.get('num_codebooks', 'N/A')} codebooks")
    
    lyra_info = lyra.get_model_info()
    if lyra_info:
        print(f"Lyra v2: {lyra_info.get('bitrate_bps', 'N/A')} bps target")
    
    # Run evaluation
    print("\n--- Running Evaluation ---")
    all_results = []
    
    for audio_path in audio_files:
        print(f"\nProcessing: {audio_path.name}")
        
        # Mimi evaluation with different layer drops
        if mimi.model:
            results = evaluate_codec(
                mimi, str(audio_path), "Mimi",
                drop_layers_list=[0, 1, 2, 4]
            )
            all_results.extend(results)
        
        # Lyra evaluation (if available)
        if lyra.available:
            results = evaluate_codec(
                lyra, str(audio_path), "Lyra_v2",
                drop_layers_list=[0]
            )
            all_results.extend(results)
    
    # Save results
    if all_results:
        df = pd.DataFrame(all_results)
        csv_path = output_dir / "results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n--- Results saved to {csv_path} ---")
        print(df.to_string(index=False))
    else:
        print("\nNo results generated. Check codec availability.")
    
    print("\n" + "=" * 60)
    print("Evaluation Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
