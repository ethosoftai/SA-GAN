#!/usr/bin/env python3
"""
GDAL PDS Kurulum Script'i
PDS sürücüsünü ve GDAL_DATA ortam değişkenini kontrol eder/kurar
"""

import os
import sys
from osgeo import gdal

def check_pds_driver():
    """
    PDS sürücüsünün mevcut olup olmadığını kontrol et
    """
    print("[*] GDAL PDS sürücüsü kontrol ediliyor...")
    
    driver = gdal.GetDriverByName('PDS')
    if driver is None:
        print("[✗] HATA: GDAL içinde PDS sürücüsü bulunamadı!")
        print("[*] Konteynerdeki kütüphaneler eksik olabilir")
        return False
    else:
        print(f"[✓] {driver.LongName} sürücüsü aktif")
        return True

def setup_gdal_data():
    """
    GDAL_DATA ortam değişkenini ayarla
    """
    print("\n[*] GDAL_DATA yolu ayarlanıyor...")
    
    possible_paths = [
        "/usr/share/gdal",
        "/usr/local/share/gdal",
        "/opt/conda/share/gdal",
        "/arf/sw/lib/gdal",
    ]
    
    gdal_found = False
    for path in possible_paths:
        if os.path.exists(path):
            gcs_csv = os.path.join(path, "gcs.csv")
            if os.path.exists(gcs_csv):
                os.environ['GDAL_DATA'] = path
                print(f"[✓] GDAL_DATA ayarlandı: {path}")
                gdal_found = True
                break
    
    if not gdal_found:
        print("[!] GDAL_DATA klasörü bulunamadı")
        print("[*] Sistemde GDAL verileri olmayabilir")
    
    # Mevcut GDAL_DATA'yı göster
    current_gdal_data = os.environ.get('GDAL_DATA', 'Ayarlanmamış')
    print(f"[*] Mevcut GDAL_DATA: {current_gdal_data}")
    
    return gdal_found

if __name__ == "__main__":
    print("=" * 60)
    print("GDAL PDS Kurulum Kontrol")
    print("=" * 60)
    
    driver_ok = check_pds_driver()
    data_ok = setup_gdal_data()
    
    print("\n" + "=" * 60)
    if driver_ok and data_ok:
        print("[✓] Tüm kontroller başarılı")
        sys.exit(0)
    else:
        print("[!] Bazı kontroller başarısız oldu")
        sys.exit(1)
