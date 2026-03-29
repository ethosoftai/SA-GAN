#!/usr/bin/env python3
"""
Lunar 60m Downloader
LROC WAC GLD100 dosyalarını NASA PDS sunucusundan indir
"""

import os
import requests
import argparse
from pathlib import Path

class LunarDownloader:
    def __init__(self, data_dir="/arf/scratch/egitimg16u1/lunar_sr_dataset/raw_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.base_url = "https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/WAC_GLD100/"
        self.file_root = "WAC_GLD100_E30"
    
    def download_files(self, count=5, timeout=60):
        """
        Dosyaları indir
        """
        print(f"[*] {count} dosya indirilecek")
        print(f"[*] Hedef dizin: {self.data_dir}")
        
        for i in range(1, count + 1):
            file_num = str(i).zfill(2)
            files = [
                f"{self.file_root}{file_num}.IMG",
                f"{self.file_root}{file_num}.LBL",
            ]
            
            for filename in files:
                url = self.base_url + filename
                filepath = self.data_dir / filename
                
                if filepath.exists():
                    size_mb = filepath.stat().st_size / (1024**2)
                    print(f"[✓] {filename} zaten var ({size_mb:.2f} MB)")
                    continue
                
                try:
                    print(f"[↓] İndiriliyor: {filename}...")
                    response = requests.get(url, stream=True, timeout=timeout)
                    response.raise_for_status()
                    
                    with open(filepath, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                    
                    size_mb = filepath.stat().st_size / (1024**2)
                    print(f"[✓] {filename} indirildi ({size_mb:.2f} MB)")
                
                except Exception as e:
                    print(f"[✗] {filename} indirme hatası: {e}")
    
    def list_files(self):
        """
        İndirilen dosyaları listele
        """
        print(f"\n[*] {self.data_dir} içeriği:")
        total_size = 0
        for file in sorted(self.data_dir.glob("*")):
            size_mb = file.stat().st_size / (1024**2)
            total_size += file.stat().st_size
            print(f"  - {file.name}: {size_mb:.2f} MB")
        
        total_gb = total_size / (1024**3)
        print(f"\nToplam: {total_gb:.2f} GB")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lunar 60m LROC dosyalarını indir")
    parser.add_argument("-d", "--dir", default="/arf/scratch/egitimg16u1/lunar_sr_dataset/raw_data",
                        help="Download dizini")
    parser.add_argument("-c", "--count", type=int, default=5,
                        help="İndirilecek dosya çiftleri")
    parser.add_argument("-t", "--timeout", type=int, default=60,
                        help="İndirme timeout'u (saniye)")
    
    args = parser.parse_args()
    
    downloader = LunarDownloader(args.dir)
    downloader.download_files(args.count, args.timeout)
    downloader.list_files()
