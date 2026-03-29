#!/usr/bin/env python3
"""
GPU Kontrol Script'i
TensorFlow ve PyTorch'un kurulu olup olmadığını ve GPU'nun çalışıp çalışmadığını kontrol eder.
"""

import sys

try:
    import tensorflow as tf
    print("[✓] TensorFlow kurulu")
    print(f"  Versiyon: {tf.__version__}")
except ImportError:
    print("[✗] TensorFlow kurulu değil")

try:
    import torch
    print("[✓] PyTorch kurulu")
    print(f"  Versiyon: {torch.__version__}")
    print(f"  CUDA Versiyonu: {torch.version.cuda}")
    
    if torch.cuda.is_available():
        print(f"  GPU Adı: {torch.cuda.get_device_name(torch.cuda.current_device())}")
        print(f"  GPU Sayısı: {torch.cuda.device_count()}")
    else:
        print("  [!] GPU bulunamadı")
except ImportError:
    print("[✗] PyTorch kurulu değil")

# nvidia-smi çalıştır
try:
    import subprocess
    print("\n--- nvidia-smi Çıktısı ---")
    subprocess.run(['nvidia-smi'])
except Exception as e:
    print(f"[!] nvidia-smi çalıştırılamadı: {e}")
