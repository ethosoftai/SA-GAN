#!/usr/bin/env python3
"""
DTM Downloader Script'i
URL listesinden DTM dosyalarını paralel olarak indir
"""

import os
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from pathlib import Path
import time

class DTMDownloader:
    def __init__(self, url_file="dtm_urls.txt", base_dir="./dtm_data", 
                 max_workers=16, timeout=60):
        self.url_file = url_file
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.max_workers = max_workers
        self.timeout = timeout
        self.failed_urls = []
    
    def download_file(self, url):
        """
        Tek bir dosyayı indir
        """
        try:
            parts = url.split('/')
            filename = parts[-1]
            filepath = self.base_dir / filename
            
            # Dosya zaten varsa atla
            if filepath.exists():
                return (filename, 'exists', filepath.stat().st_size)
            
            # İndir
            response = requests.get(url, timeout=self.timeout, stream=True)
            response.raise_for_status()
            
            # Üst dizinleri oluştur
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            
            return (filename, 'success', filepath.stat().st_size)
        
        except Exception as e:
            self.failed_urls.append(url)
            return (filename, 'failed', str(e)[:50])
    
    def download_all(self):
        """
        Tüm URL'leri paralel olarak indir
        """
        if not os.path.exists(self.url_file):
            print(f"[!] Dosya bulunamadı: {self.url_file}")
            return
        
        with open(self.url_file, 'r') as f:
            urls = [line.strip() for line in f if line.strip()]
        
        print(f"[*] {len(urls)} dosya indirilecek")
        print(f"[*] Paralel işçi: {self.max_workers}")
        print(f"[*] Hedef dizin: {self.base_dir}\n")
        
        start_time = time.time()
        success_count = 0
        failed_count = 0
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self.download_file, url): url for url in urls}
            
            for future in as_completed(futures):
                filename, status, info = future.result()
                
                if status == 'success':
                    size_mb = info / (1024**2)
                    print(f"[✓] {filename} ({size_mb:.2f} MB)")
                    success_count += 1
                elif status == 'exists':
                    size_mb = info / (1024**2)
                    print(f"[↪] {filename} zaten var ({size_mb:.2f} MB)")
                else:
                    print(f"[✗] {filename} - Hata: {info}")
                    failed_count += 1
        
        # Özet
        elapsed = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"İndirme Tamamlandı!")
        print(f"Başarılı: {success_count}")
        print(f"Başarısız: {failed_count}")
        print(f"Süre: {elapsed:.1f} saniye")
        print(f"{'='*60}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DTM dosyalarını indir")
    parser.add_argument("-f", "--file", default="dtm_urls.txt",
                        help="URL listesi dosyası")
    parser.add_argument("-o", "--output", default="./dtm_data",
                        help="Çıkış dizini")
    parser.add_argument("-w", "--workers", type=int, default=16,
                        help="Paralel işçi sayısı")
    parser.add_argument("-t", "--timeout", type=int, default=60,
                        help="İndirme timeout'u")
    
    args = parser.parse_args()
    
    downloader = DTMDownloader(args.file, args.output, args.workers, args.timeout)
    downloader.download_all()
