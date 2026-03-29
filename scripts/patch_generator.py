#!/usr/bin/env python3
"""
Patch Generator Script'i
LROC dosyalarından 256x256 patch'ler oluşturur
"""

import os
import argparse
import numpy as np
from pathlib import Path

try:
    import rasterio
    from rasterio.windows import Window
except ImportError:
    print("[!] rasterio kurulu değil. 'pip install rasterio' çalıştırın")
    exit(1)

class PatchGenerator:
    def __init__(self, patch_size=256, output_dir="/arf/scratch/egitimg16u1/lunar_sr_dataset/patches"):
        self.patch_size = patch_size
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_patches(self, lroc_file):
        """
        LROC dosyasından patch'ler oluştur
        """
        if not os.path.exists(lroc_file):
            print(f"[!] Dosya bulunamadı: {lroc_file}")
            return 0
        
        try:
            print(f"[*] {lroc_file} işleniyor...")
            
            with rasterio.open(lroc_file) as src:
                width = src.width
                height = src.height
                
                print(f"[*] Dosya boyutu: {width} × {height}")
                print(f"[*] Patch boyutu: {self.patch_size} × {self.patch_size}")
                
                patch_count = 0
                
                # Patch'leri kaydır ve oluştur
                for y in range(0, height - self.patch_size, self.patch_size):
                    for x in range(0, width - self.patch_size, self.patch_size):
                        window = Window(x, y, self.patch_size, self.patch_size)
                        data = src.read(1, window=window)
                        
                        # Patch dosyasını kaydet
                        patch_path = self.output_dir / f"patch_{patch_count:06d}.npy"
                        np.save(patch_path, data)
                        patch_count += 1
                        
                        if patch_count % 100 == 0:
                            print(f"[*] {patch_count} patch oluşturuldu...")
                
                print(f"[✓] Toplam {patch_count} patch oluşturuldu")
                print(f"[*] Çıkış dizini: {self.output_dir}")
                
                return patch_count
        
        except Exception as e:
            print(f"[!] Hata: {e}")
            return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LROC dosyalarından patch oluştur")
    parser.add_argument("file", help="Okunacak LROC dosyasının yolu")
    parser.add_argument("-s", "--size", type=int, default=256,
                        help="Patch boyutu (default: 256)")
    parser.add_argument("-o", "--output", 
                        default="/arf/scratch/egitimg16u1/lunar_sr_dataset/patches",
                        help="Çıkış dizini")
    
    args = parser.parse_args()
    
    generator = PatchGenerator(args.size, args.output)
    count = generator.generate_patches(args.file)
    
    print(f"\nİşlem tamamlandı: {count} patch")
