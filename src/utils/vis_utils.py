import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

def plot_difference_map(tar, pred, fname, output_dir='./visualizations'):
    """Ground truth vs prediction 2D difference heatmap."""
    diff = np.abs(tar - pred)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), dpi=150)
    
    im0 = axes[0].imshow(tar, cmap='terrain')
    axes[0].set_title('Ground Truth (2m/px)', fontsize=12)
    plt.colorbar(im0, ax=axes[0], fraction=0.046)
    
    im1 = axes[1].imshow(pred, cmap='terrain')
    axes[1].set_title('Model Prediction (2m/px)', fontsize=12)
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    
    im2 = axes[2].imshow(diff, cmap='hot')
    axes[2].set_title(f'|Diff| — MAE: {diff.mean():.4f}, Max: {diff.max():.4f}', fontsize=12)
    plt.colorbar(im2, ax=axes[2], fraction=0.046)
    
    for ax in axes:
        ax.axis('off')
        
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    base = fname.replace('.npz', '')
    out_path = os.path.join(output_dir, f'{base}_diff_map.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"[+] Difference map saved: {out_path}")
    plt.close()

def plot_3d_comparison(inp, tar, pred, fname, output_dir='./visualizations', downsample=4, crop=512, elev=35, azim=225):
    """Generates a 3 figure 3D plot side-by-side comparison."""
    ds = downsample
    inp_ds = inp[::ds, ::ds]
    tar_ds = tar[::ds, ::ds]
    pred_ds = pred[::ds, ::ds]

    h, w = inp_ds.shape
    X, Y = np.meshgrid(np.arange(w), np.arange(h))

    vmin = min(tar_ds.min(), pred_ds.min(), inp_ds.min())
    vmax = max(tar_ds.max(), pred_ds.max(), inp_ds.max())

    fig = plt.figure(figsize=(24, 7), dpi=150)
    fig.suptitle(f'3D Surface Comparison — {fname}\nCrop: {crop}×{crop} | Downsample: {ds}×',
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
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect(None, zoom=0.85)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    base = fname.replace('.npz', '')
    out_path = os.path.join(output_dir, f'{base}_3d_comparison.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight', pad_inches=0.3)
    print(f"\n[+] 3D plot saved: {out_path}")
    plt.close()

    # Create difference map
    plot_difference_map(tar, pred, fname, output_dir=output_dir)
