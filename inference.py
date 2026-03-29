import os
import glob
import argparse
import numpy as np
import torch
from src.models import Generator
from src.utils import plot_3d_comparison

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_sample(data_dir, filename=None, crop_size=512):
    """Takes a random crop from a target .npz file."""
    if filename:
        candidates = glob.glob(os.path.join(data_dir, f'*{filename}*'))
        if not candidates:
            raise FileNotFoundError(f"File containing '{filename}' not found in {data_dir}")
        path = candidates[0]
    else:
        files = sorted(glob.glob(os.path.join(data_dir, '*.npz')))
        if not files:
            raise FileNotFoundError(f"No .npz files found in {data_dir}")
        path = np.random.choice(files)

    print(f"[*] File: {os.path.basename(path)}")
    data = np.load(path)
    inp = data['input'].astype(np.float32)
    tar = data['target'].astype(np.float32)

    h, w = inp.shape
    cs = crop_size
    assert h >= cs and w >= cs, f"Image ({h}x{w}) is smaller than crop size ({cs})!"

    cy, cx = h // 2, w // 2
    margin = min(cy - cs // 2, cx - cs // 2, 100)
    y = np.random.randint(cy - cs // 2 - margin, cy - cs // 2 + margin + 1)
    x = np.random.randint(cx - cs // 2 - margin, cx - cs // 2 + margin + 1)
    y = max(0, min(y, h - cs))
    x = max(0, min(x, w - cs))

    print(f"    Shape: {inp.shape} → crop [{y}:{y+cs}, {x}:{x+cs}]")
    return inp[y:y+cs, x:x+cs], tar[y:y+cs, x:x+cs], os.path.basename(path)

def run_inference(gen, inp_crop):
    inp_t = torch.from_numpy(inp_crop).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred_t = gen(inp_t)
    return pred_t.squeeze().cpu().numpy()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, default=None, help='NPZ filename without extension')
    parser.add_argument('--data_dir', type=str, default='./training_pairs')
    parser.add_argument('--crop', type=int, default=512, help='Crop size (default: 512, model input size)')
    parser.add_argument('--model', type=str, default='./saved_models/generator_best.pth', help='Generator model path')
    parser.add_argument('--out_dir', type=str, default='./visualizations', help='Output directory for plots')
    parser.add_argument('--downsample', type=int, default=4, help='Downsample factor for 3D plot')
    parser.add_argument('--elev', type=float, default=35, help='3D view elevation')
    parser.add_argument('--azim', type=float, default=225, help='3D view azimuth')
    args = parser.parse_args()

    print(f"[*] Loading model: {args.model}")
    gen = Generator().to(DEVICE)
    try:
        state = torch.load(args.model, map_location=DEVICE, weights_only=True)
        gen.load_state_dict(state)
        gen.eval()
        print(f"[+] Model loaded on {DEVICE}")
    except FileNotFoundError:
        print("[!] Warning: Checkpoint not found, using untrained generator for demo purposes.")

    inp_crop, tar_crop, fname = load_sample(args.data_dir, args.file, args.crop)
    
    print("[*] Running model inference...")
    pred_crop = run_inference(gen, inp_crop)

    print("[*] Creating 3D surface plot...")
    plot_3d_comparison(inp_crop, tar_crop, pred_crop, fname, 
                       output_dir=args.out_dir, 
                       downsample=args.downsample, 
                       crop=args.crop, 
                       elev=args.elev, 
                       azim=args.azim)

    mae = np.mean(np.abs(tar_crop - pred_crop))
    rmse = np.sqrt(np.mean((tar_crop - pred_crop) ** 2))
    corr = np.corrcoef(tar_crop.flatten(), pred_crop.flatten())[0, 1]
    
    print(f"\n{'='*40}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  Correlation: {corr:.4f}")
    print(f"{'='*40}")

if __name__ == '__main__':
    main()
