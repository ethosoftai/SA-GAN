#!/usr/bin/env python3
"""
Model Yükleyici Script'i
Qwen 3.5 LLM modelini yükler ve basit bir test çalıştırır.
"""

import torch
from transformers import pipeline
import argparse

def load_and_test_model(model_id="Qwen/Qwen3.5-27B-FP8", test_prompt=None):
    """
    Modeli yükle ve test et
    """
    print(f"[*] Model yükleniyor: {model_id}")
    print(f"[*] Device: cuda (GPU)")
    
    try:
        pipe = pipeline(
            "text-generation",
            model=model_id,
            device_map="cuda",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
        print(f"[✓] Model başarıyla yüklendi!")
        
        if test_prompt:
            print(f"\n[*] Test prompt çalıştırılıyor...")
            print(f"Prompt: {test_prompt}")
            
            result = pipe(test_prompt, max_length=100)
            print(f"Cevap: {result[0]['generated_text']}")
        
        return pipe
    
    except Exception as e:
        print(f"[✗] Model yükleme hatası: {e}")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM modelini yükle ve test et")
    parser.add_argument("--model", default="Qwen/Qwen3.5-27B-FP8",
                        help="Yüklenecek model ID'si")
    parser.add_argument("--prompt", help="Test prompt'u")
    
    args = parser.parse_args()
    load_and_test_model(args.model, args.prompt)
