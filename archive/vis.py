"""

3D Surface Karşılaştırma: Input (60m/px) vs Ground Truth (2m/px) vs Model Prediction (2m/px)

Kullanım:

  python visualize_3d.py                          # Rastgele bir örnek seç

  python visualize_3d.py --file NAC_DTM_SPARIM3   # Belirli bir dosya

  python visualize_3d.py --crop 1024              # Crop boyutu (default 512)

"""

import os

import sys

import glob

import argparse

import numpy as np

import torch

import torch.nn as nn

import matplotlib

matplotlib.use('Agg')  # Headless sunucu için

import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D

from matplotlib import cm



# ============================================================

# MODEL TANIMI (eğitim koduyla aynı)

# ============================================================

class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),

            nn.InstanceNorm2d(channels),

            nn.LeakyReLU(0.2, True),

            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),

            nn.InstanceNorm2d(channels),

        )

    def forward(self, x):

        return x + self.block(x)



class Generator(nn.Module):

    def __init__(self):

        super().__init__()

        self.enc1 = nn.Sequential(nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2, True))

        self.enc2 = nn.Sequential(nn.Conv2d(64, 128, 4, 2, 1), nn.InstanceNorm2d(128), nn.LeakyReLU(0.2, True))

        self.enc3 = nn.Sequential(nn.Conv2d(128, 256, 4, 2, 1), nn.InstanceNorm2d(256), nn.LeakyReLU(0.2, True))

        self.bottleneck = nn.Sequential(*[ResidualBlock(256) for _ in range(8)])

        self.dec3 = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.InstanceNorm2d(128), nn.ReLU(True))

        self.dec2 = nn.Sequential(nn.ConvTranspose2d(256, 64, 4, 2, 1), nn.InstanceNorm2d(64), nn.ReLU(True))

        self.dec1 = nn.Sequential(nn.ConvTranspose2d(128, 1, 4, 2, 1), nn.Tanh())

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(e1)

        e3 = self.enc3(e2)

        b = self.bottleneck(e3)

        d3 = self.dec3(b)

        d2 = self.dec2(torch.cat([d3, e2], 1))

        d1 = self.dec1(torch.cat([d2, e1], 1))

        return d1



# ============================================================

# AYARLAR

# ============================================================

DATA_DIR = './training_pairs'

MODEL_PATH = './saved_models/generator_best.pth'

OUTPUT_DIR = './visualizations'

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'



def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument('--file', type=str, default=None,

                        help='NPZ dosya adı (uzantısız), örn: NAC_DTM_SPARIM3')

    parser.add_argument('--crop', type=int, default=512,

                        help='Crop boyutu (default: 512, model input boyutu)')

    parser.add_argument('--model', type=str, default=MODEL_PATH,

                        help='Generator model yolu')

    parser.add_argument('--downsample', type=int, default=4,

                        help='3D plot için downsample faktörü (hız için)')

    parser.add_argument('--elev', type=float, default=35,

                        help='3D görüntüleme açısı (elevation)')

    parser.add_argument('--azim', type=float, default=225,

                        help='3D görüntüleme açısı (azimuth)')

    return parser.parse_args()



def load_sample(data_dir, filename=None, crop_size=512):

    """Bir npz dosyasından rastgele crop al."""

    if filename:

        # Dosya adını bul

        candidates = glob.glob(os.path.join(data_dir, f'*{filename}*'))

        if not candidates:

            raise FileNotFoundError(f"'{filename}' içeren dosya bulunamadı: {data_dir}")

        path = candidates[0]

    else:

        files = sorted(glob.glob(os.path.join(data_dir, '*.npz')))

        if not files:

            raise FileNotFoundError(f"Hiç npz bulunamadı: {data_dir}")

        path = np.random.choice(files)



    print(f"[*] Dosya: {os.path.basename(path)}")

    data = np.load(path)

    inp = data['input'].astype(np.float32)

    tar = data['target'].astype(np.float32)



    h, w = inp.shape

    cs = crop_size

    assert h >= cs and w >= cs, f"Görüntü ({h}x{w}) crop boyutundan ({cs}) küçük!"



    # Merkeze yakın rastgele crop

    cy, cx = h // 2, w // 2

    margin = min(cy - cs // 2, cx - cs // 2, 100)

    y = np.random.randint(cy - cs // 2 - margin, cy - cs // 2 + margin + 1)

    x = np.random.randint(cx - cs // 2 - margin, cx - cs // 2 + margin + 1)

    y = max(0, min(y, h - cs))

    x = max(0, min(x, w - cs))



    print(f"    Shape: {inp.shape} → crop [{y}:{y+cs}, {x}:{x+cs}]")

    return inp[y:y+cs, x:x+cs], tar[y:y+cs, x:x+cs], os.path.basename(path)



def run_inference(gen, inp_crop):

    """Model ile prediction üret."""

    inp_t = torch.from_numpy(inp_crop).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        pred_t = gen(inp_t)

    return pred_t.squeeze().cpu().numpy()



def plot_3d_comparison(inp, tar, pred, fname, args):

    """3 adet 3D surface plot yan yana."""

    ds = args.downsample

    inp_ds = inp[::ds, ::ds]

    tar_ds = tar[::ds, ::ds]

    pred_ds = pred[::ds, ::ds]



    h, w = inp_ds.shape

    X, Y = np.meshgrid(np.arange(w), np.arange(h))



    # Ortak renk skalası (ground truth bazlı)

    vmin = min(tar_ds.min(), pred_ds.min(), inp_ds.min())

    vmax = max(tar_ds.max(), pred_ds.max(), inp_ds.max())



    fig = plt.figure(figsize=(24, 7), dpi=150)

    fig.suptitle(f'3D Surface Karşılaştırma — {fname}\n'

                 f'Crop: {args.crop}×{args.crop} | Downsample: {ds}×',

                 fontsize=14, fontweight='bold', y=1.02)



    titles = [

        f'Input (60m/px)\nRange: [{inp_ds.min():.1f}, {inp_ds.max():.1f}]',

        f'Ground Truth (2m/px)\nRange: [{tar_ds.min():.1f}, {tar_ds.max():.1f}]',

        f'Model Prediction (2m/px)\nRange: [{pred_ds.min():.1f}, {pred_ds.max():.1f}]',

    ]

    surfaces = [inp_ds, tar_ds, pred_ds]



    for idx, (surf, title) in enumerate(zip(surfaces, titles)):

        ax = fig.add_subplot(1, 3, idx + 1, projection='3d')

        ax.plot_surface(X, Y, surf, cmap='terrain', linewidth=0,

                        antialiased=True, alpha=0.9,

                        vmin=vmin, vmax=vmax,

                        rstride=1, cstride=1)

        ax.set_title(title, fontsize=11, pad=10)

        ax.set_xlabel('X (px)')

        ax.set_ylabel('Y (px)')

        ax.set_zlabel('Elevation')

        ax.view_init(elev=args.elev, azim=args.azim)

        ax.set_box_aspect(None, zoom=0.85)



    plt.tight_layout()



    # Kaydet

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    base = fname.replace('.npz', '')

    out_path = os.path.join(OUTPUT_DIR, f'{base}_3d_comparison.png')

    fig.savefig(out_path, dpi=150, bbox_inches='tight', pad_inches=0.3)

    print(f"\n[+] 3D plot kaydedildi: {out_path}")

    plt.close()



    # Ek: fark haritası (2D)

    plot_difference_map(tar, pred, fname)



def plot_difference_map(tar, pred, fname):

    """Ground truth vs prediction fark haritası (2D heatmap)."""

    diff = np.abs(tar - pred)



    fig, axes = plt.subplots(1, 3, figsize=(20, 6), dpi=150)



    im0 = axes[0].imshow(tar, cmap='terrain')

    axes[0].set_title('Ground Truth (2m/px)', fontsize=12)

    plt.colorbar(im0, ax=axes[0], fraction=0.046)



    im1 = axes[1].imshow(pred, cmap='terrain')

    axes[1].set_title('Model Prediction (2m/px)', fontsize=12)

    plt.colorbar(im1, ax=axes[1], fraction=0.046)



    im2 = axes[2].imshow(diff, cmap='hot')

    axes[2].set_title(f'|Fark| — MAE: {diff.mean():.4f}, Max: {diff.max():.4f}', fontsize=12)

    plt.colorbar(im2, ax=axes[2], fraction=0.046)



    for ax in axes:

        ax.axis('off')



    plt.tight_layout()

    base = fname.replace('.npz', '')

    out_path = os.path.join(OUTPUT_DIR, f'{base}_diff_map.png')

    fig.savefig(out_path, dpi=150, bbox_inches='tight')

    print(f"[+] Fark haritası kaydedildi: {out_path}")

    plt.close()



def main():

    args = parse_args()



    # Model yükle

    print(f"[*] Model yükleniyor: {args.model}")

    gen = Generator().to(DEVICE)

    state = torch.load(args.model, map_location=DEVICE, weights_only=True)

    gen.load_state_dict(state)

    gen.eval()

    print(f"[+] Model yüklendi ({DEVICE})")



    # Veri yükle

    inp_crop, tar_crop, fname = load_sample(DATA_DIR, args.file, args.crop)

    print(f"    Input  range: [{inp_crop.min():.2f}, {inp_crop.max():.2f}]")

    print(f"    Target range: [{tar_crop.min():.2f}, {tar_crop.max():.2f}]")



    # Inference

    print("[*] Model inference çalışıyor...")

    pred_crop = run_inference(gen, inp_crop)

    print(f"    Pred   range: [{pred_crop.min():.2f}, {pred_crop.max():.2f}]")



    # 3D Plot

    print("[*] 3D surface plot oluşturuluyor...")

    plot_3d_comparison(inp_crop, tar_crop, pred_crop, fname, args)



    # İstatistikler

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
