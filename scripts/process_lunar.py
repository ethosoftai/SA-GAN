import os
import re
import rasterio
import numpy as np
from scipy.ndimage import zoom
from rasterio.windows import from_bounds, Window

# Ayarlar
SLDEM_60M_PATH = 'Lunar_60m_DEM_60N60S.tif'
MANIFEST_FILE = 'dataset_manifest.csv'
OUTPUT_FILE = 'single_sample.npz'

def get_actual_image_path(lbl_path):
    try:
        with open(lbl_path, 'r', encoding='latin-1') as f:
            match = re.search(r'\^IMAGE\s*=\s*\("?([^"\s]+)"?', f.read())
            if match: return os.path.join(os.path.dirname(lbl_path), match.group(1))
    except: return None
    return None

def normalize(data):
    # NaN/NoData temizle
    data = np.where(data < -1e30, np.nan, data)
    data = np.nan_to_num(data, nan=np.nanmedian(data))
    # [-1, 1] arası normalize et
    d_min, d_max = np.min(data), np.max(data)
    if d_max - d_min == 0: return np.zeros_like(data)
    return 2 * (data - d_min) / (d_max - d_min) - 1

def extract_one():
    with open(MANIFEST_FILE, 'r') as f:
        line = f.readlines()[1] # Sadece ilk satırı al
        
    parts = line.strip().split(',')
    lbl_path = parts[0]
    img_path = get_actual_image_path(lbl_path)
    min_lat, max_lat, min_lon, max_lon = map(float, parts[1:])
    
    # 2m Target
    with rasterio.open(img_path) as src:
        target = src.read(1).astype(np.float32)
        
    # 60m Input
    with rasterio.open(SLDEM_60M_PATH) as src_60m:
        win = from_bounds(min_lon, min_lat, max_lon, max_lat, src_60m.transform)
        inp = src_60m.read(1, window=Window(win.col_off, win.row_off, max(4, int(win.width)), max(4, int(win.height)))).astype(np.float32)
        
    # Resize
    inp_resized = zoom(inp, (target.shape[0]/inp.shape[0], target.shape[1]/inp.shape[1]), order=1)
    
    # Save
    np.savez_compressed(OUTPUT_FILE, input=normalize(inp_resized), target=normalize(target))
    print(f"[+] '{OUTPUT_FILE}' başarıyla oluşturuldu. Boyut: {target.shape}")

if __name__ == "__main__":
    extract_one()
