#!/usr/bin/env python3
"""
PDS Parser Script'i
PDS .LBL dosyalarını analiz eder ve LINES/SAMPLES parametrelerini çıkartır
"""

import re
import os
import argparse
from pathlib import Path

class PDSParser:
    @staticmethod
    def parse_lbl_file(lbl_path):
        """
        PDS .LBL dosyasını parse et
        """
        lines_count = None
        samples_count = None
        
        if not os.path.exists(lbl_path):
            print(f"[!] Dosya bulunamadı: {lbl_path}")
            return None, None
        
        print(f"[*] {lbl_path} analiz ediliyor...")
        
        try:
            with open(lbl_path, 'r', encoding='utf-8', errors='ignore') as f:
                content_lines = f.readlines()
            
            # LINES ve SAMPLES parametrelerini ara
            for line in content_lines:
                if 'LINES' in line and '=' in line:
                    try:
                        match = re.search(r'=\s*(\d+)', line)
                        if match:
                            lines_count = int(match.group(1))
                    except:
                        pass
                
                if 'SAMPLES' in line and '=' in line:
                    try:
                        match = re.search(r'=\s*(\d+)', line)
                        if match:
                            samples_count = int(match.group(1))
                    except:
                        pass
            
            if lines_count and samples_count:
                print(f"[✓] Boyutlar bulundu: {lines_count} × {samples_count}")
                return lines_count, samples_count
            else:
                print("[!] Boyutlar bulunamadı")
                return None, None
        
        except Exception as e:
            print(f"[!] Parse hatası: {e}")
            return None, None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PDS .LBL dosyasını parse et")
    parser.add_argument("file", help="Okunacak .LBL dosyasının yolu")
    
    args = parser.parse_args()
    
    lines, samples = PDSParser.parse_lbl_file(args.file)
    if lines and samples:
        print(f"\nSonuç: {lines} × {samples}")
