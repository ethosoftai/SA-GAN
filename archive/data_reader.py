#!/usr/bin/env python3
"""
Veri Okuyucu Script'i
JSONL format dosyalarından veri okur ve örnek gösterir.
"""

import json
import os
import argparse

def read_jsonl_samples(filepath, num_samples=3):
    """
    JSONL dosyasından örnek verileri oku
    """
    print(f"[*] Dosya okunuyor: {filepath}")
    
    if not os.path.exists(filepath):
        print(f"[!] Dosya bulunamadı: {filepath}")
        return
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for i in range(num_samples):
                line = f.readline()
                if not line:
                    print(f"[*] Dosyada {i} satır kaldı")
                    break
                
                try:
                    data = json.loads(line)
                    print(f"\n--- Örnek {i+1} ---")
                    
                    for key, value in data.items():
                        if isinstance(value, str) and len(value) > 150:
                            print(f"{key}: {value[:150]}...")
                        else:
                            print(f"{key}: {value}")
                except json.JSONDecodeError as e:
                    print(f"[!] JSON parse hatası (satır {i+1}): {e}")
    
    except Exception as e:
        print(f"[!] Dosya okuma hatası: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JSONL dosyasından veri oku")
    parser.add_argument("file", nargs="?", default="data/mc4tr/mc4_tr_sample_100k.jsonl",
                        help="Okunacak JSONL dosyasının yolu")
    parser.add_argument("-n", "--num-samples", type=int, default=3,
                        help="Gösterilecek örnek sayısı")
    
    args = parser.parse_args()
    read_jsonl_samples(args.file, args.num_samples)
