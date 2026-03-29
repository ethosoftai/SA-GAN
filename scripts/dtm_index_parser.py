#!/usr/bin/env python3
"""
DTM Index Parser Script'i
NASA PDS DTM index dosyasını parse eder ve URL listesi oluşturur
"""

import csv
import random
import os
import argparse
from pathlib import Path

class DTMIndexParser:
    def __init__(self, index_file="CUMINDEX_CURRENT.TAB", 
                 output_file="dtm_urls.txt",
                 base_url="https://pds.lroc.im-ldi.com/data/"):
        self.index_file = index_file
        self.output_file = output_file
        self.base_url = base_url
    
    def parse_and_randomize(self, target_count=1000):
        """
        İndeks dosyasını parse et ve rastgele seç
        """
        print("[*] İndeks taranıyor...")
        
        if not os.path.exists(self.index_file):
            print(f"[!] Dosya bulunamadı: {self.index_file}")
            print("[*] İndeks dosyasını https://pds.lroc.im-ldi.com adresinden indirin")
            return False
        
        all_dtm_urls = []
        
        try:
            with open(self.index_file, 'r', encoding='utf-8', errors='ignore') as f:
                reader = csv.DictReader(f, delimiter='|')
                for row in reader:
                    if 'DTM' in str(row):
                        try:
                            filepath = row.get('FILE_NAME', '').strip('"')
                            if filepath:
                                url = self.base_url + filepath.replace('\\\\', '/')
                                all_dtm_urls.append(url)
                        except Exception as e:
                            print(f"[!] Satır parse hatası: {e}")
                            continue
            
            print(f"[✓] Toplam {len(all_dtm_urls)} DTM URL bulundu")
            
            # Rastgele seç
            random.seed(42)  # Reproducible
            random.shuffle(all_dtm_urls)
            selected_urls = all_dtm_urls[:target_count]
            
            # Dosyaya kaydet
            with open(self.output_file, 'w', encoding='utf-8') as f:
                for url in selected_urls:
                    f.write(url + '\n')
            
            print(f"[✓] {len(selected_urls)} URL {self.output_file} dosyasına kaydedildi")
            
            # İlk birkaç örneği göster
            print(f"\n[*] İlk 3 URL örneği:")
            for url in selected_urls[:3]:
                print(f"  - {url[:80]}...")
            
            return True
        
        except Exception as e:
            print(f"[!] Parse hatası: {e}")
            return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DTM index dosyasını parse et")
    parser.add_argument("-i", "--index", default="CUMINDEX_CURRENT.TAB",
                        help="Index dosyasının yolu")
    parser.add_argument("-o", "--output", default="dtm_urls.txt",
                        help="Çıkış dosyası")
    parser.add_argument("-c", "--count", type=int, default=1000,
                        help="Seçilecek URL sayısı")
    
    args = parser.parse_args()
    
    parser_obj = DTMIndexParser(args.index, args.output)
    success = parser_obj.parse_and_randomize(args.count)
    
    if success and os.path.exists(args.output):
        with open(args.output, 'r') as f:
            urls = f.readlines()
        print(f"\n[✓] Hazır: {len(urls)} URL")
