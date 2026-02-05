"""
Online Trial Script - Audio Codec Streaming Simulation

This script simulates an online/streaming scenario:
1. Read audio in chunks (simulating real-time capture)
2. Encode chunks to tokens
3. Optionally simulate network transmission (delay, packet loss)
4. Decode and measure latency
"""

import os
import time
import torch
import numpy as np
from pathlib import Path
import scipy.io.wavfile

# Try importing transformers for Mimi
try:
    from transformers import MimiModel
    MIMI_AVAILABLE = True
except ImportError:
    print("Transformers Mimi not available.")
    MIMI_AVAILABLE = False


class StreamingCodecSimulator:
    """Simulates streaming audio codec processing."""
    
    def __init__(self, chunk_duration_ms=40, sample_rate=24000):
        self.chunk_duration_ms = chunk_duration_ms
        self.sample_rate = sample_rate
        self.chunk_size = int(sample_rate * chunk_duration_ms / 1000)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.model = None
        if MIMI_AVAILABLE:
            print(f"Loading Mimi model on {self.device}...")
            try:
                self.model = MimiModel.from_pretrained("kyutai/mimi").to(self.device)
                self.model.eval()
                print("Model loaded.")
            except Exception as e:
                print(f"Failed to load model: {e}")
    
    def load_audio(self, path):
        """Load audio file."""
        sr, wav = scipy.io.wavfile.read(path)
        if wav.dtype == np.int16:
            wav = wav.astype(np.float32) / 32768.0
        return wav, sr
    
    def simulate_streaming(self, audio_path, simulate_network_latency_ms=0):
        """Simulate streaming encode-decode with chunk processing.
        
        Returns:
            dict with latency statistics
        """
        if self.model is None:
            return None
            
        wav, sr = self.load_audio(audio_path)
        
        # Resample if needed
        if sr != self.sample_rate:
            import scipy.signal
            wav = scipy.signal.resample(wav, int(len(wav) * self.sample_rate / sr))
        
        # Process in chunks
        num_chunks = len(wav) // self.chunk_size
        latencies = []
        
        print(f"Processing {num_chunks} chunks of {self.chunk_duration_ms}ms each...")
        
        for i in range(num_chunks):
            chunk_start = i * self.chunk_size
            chunk_end = chunk_start + self.chunk_size
            chunk = wav[chunk_start:chunk_end]
            
            # Convert to tensor
            chunk_tensor = torch.from_numpy(chunk).float().unsqueeze(0).unsqueeze(0).to(self.device)
            
            # Measure latency
            start_time = time.perf_counter()
            
            # Encode
            with torch.no_grad():
                encoded = self.model.encode(chunk_tensor)
                codes = encoded.audio_codes
                
                # Simulate network delay
                if simulate_network_latency_ms > 0:
                    time.sleep(simulate_network_latency_ms / 1000)
                
                # Decode
                decoded = self.model.decode(codes)
            
            end_time = time.perf_counter()
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
            
            if (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{num_chunks} chunks, avg latency: {np.mean(latencies):.2f}ms")
        
        return {
            "num_chunks": num_chunks,
            "chunk_duration_ms": self.chunk_duration_ms,
            "avg_latency_ms": np.mean(latencies),
            "min_latency_ms": np.min(latencies),
            "max_latency_ms": np.max(latencies),
            "std_latency_ms": np.std(latencies),
            "total_audio_duration_sec": len(wav) / self.sample_rate,
            "realtime_factor": np.mean(latencies) / self.chunk_duration_ms
        }


def generate_test_audio(output_path, duration_sec=5.0, sample_rate=24000):
    """Generate a test audio file."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    signal = 0.5 * np.sin(2 * np.pi * 440 * t)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    scipy.io.wavfile.write(output_path, sample_rate, (signal * 32767).astype(np.int16))
    return output_path


def main():
    print("=" * 60)
    print("Audio Codec Evaluation - Online/Streaming Trial")
    print("=" * 60)
    
    # Setup
    data_dir = Path("evaluation/data")
    output_dir = Path("evaluation/output")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Get test audio
    audio_files = list(data_dir.glob("*.wav"))
    if not audio_files:
        print("Generating test audio...")
        test_path = str(data_dir / "test_signal.wav")
        generate_test_audio(test_path)
        audio_files = [Path(test_path)]
    
    # Initialize simulator
    simulator = StreamingCodecSimulator(chunk_duration_ms=40)
    
    if simulator.model is None:
        print("Model not available. Exiting.")
        return
    
    print("\n--- Streaming Simulation ---")
    
    for audio_path in audio_files:
        print(f"\nProcessing: {audio_path.name}")
        
        # Run simulation
        results = simulator.simulate_streaming(str(audio_path))
        
        if results:
            print("\n--- Results ---")
            print(f"Audio Duration: {results['total_audio_duration_sec']:.2f} sec")
            print(f"Chunks Processed: {results['num_chunks']}")
            print(f"Chunk Size: {results['chunk_duration_ms']} ms")
            print(f"Average Latency: {results['avg_latency_ms']:.2f} ms")
            print(f"Min/Max Latency: {results['min_latency_ms']:.2f} / {results['max_latency_ms']:.2f} ms")
            print(f"Real-Time Factor (RTF): {results['realtime_factor']:.3f}")
            
            # Check if real-time capable
            if results['realtime_factor'] < 1.0:
                print("[OK] Real-time capable (RTF < 1.0)")
            else:
                print("[!] Not real-time capable (RTF >= 1.0)")
    
    print("\n" + "=" * 60)
    print("Streaming Simulation Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
