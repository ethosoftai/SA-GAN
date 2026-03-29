import os
import glob
import numpy as np
import torch
import time
from tqdm import tqdm

def prepare_mmap_cache(data_dir, cache_dir):
    """
    Converts .npz files to memory-mapped .npy files.
    Prefers /dev/shm for no disk I/O, falls back to local cache if unavailable.
    """
    if not os.path.isdir('/dev/shm') or not os.access('/dev/shm', os.W_OK):
        cache_dir = './ram_cache'
        print("[!] /dev/shm unavailable, using ./ram_cache")

    os.makedirs(cache_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(data_dir, '*.npz')))
    if not files:
        raise FileNotFoundError(f"No npz files found in {data_dir}")

    count_file = os.path.join(cache_dir, "n_pairs.txt")
    if os.path.exists(count_file):
        n = int(open(count_file).read().strip())
        if os.path.exists(os.path.join(cache_dir, f"inp_{n-1}.npy")):
            print(f"[*] Cache already exists ({n} pairs). Skipping generation.")
            return n

    print(f"[*] Extracting {len(files)} npz files to npy in {cache_dir}...")
    count = 0
    total_mb = 0
    for file_idx, f in enumerate(files):
        try:
            data = np.load(f)
            inp = data['input'].astype(np.float32)
            tar = data['target'].astype(np.float32)
            
            inp_path = os.path.join(cache_dir, f"inp_{count}.npy")
            tar_path = os.path.join(cache_dir, f"tar_{count}.npy")
            
            np.save(inp_path, inp)
            np.save(tar_path, tar)
            
            total_mb += (os.path.getsize(inp_path) + os.path.getsize(tar_path)) / (1024 * 1024)
            count += 1
        except Exception as e:
            print(f"  [!] Skipped {f} due to error: {e}")
            
    with open(count_file, "w") as f_out:
        f_out.write(str(count))
        
    print(f"[+] Cache compiled. Total pairs: {count}, Size: {total_mb:.1f} MB")
    return count

def preload_to_shared_memory(data_dir):
    """
    Loads data into RAM and copies numpy arrays to shared memory.
    Because mp.spawn uses fork/spawn, shared memory tensors are shared across workers properly.
    """
    files = sorted(glob.glob(os.path.join(data_dir, '*.npz')))
    print(f"[*] Loading {len(files)} files to shared memory...")

    shared_inputs = []
    shared_targets = []

    for f in tqdm(files, desc="Loading to RAM"):
        try:
            data = np.load(f)
            inp = data['input'].astype(np.float32)
            tar = data['target'].astype(np.float32)

            # Create shared memory tensor and convert back to numpy
            inp_shared = torch.from_numpy(inp).share_memory_().numpy()
            tar_shared = torch.from_numpy(tar).share_memory_().numpy()

            shared_inputs.append(inp_shared)
            shared_targets.append(tar_shared)
        except Exception as e:
            print(f"  [!] Skip {f}: {e}")
            continue

    print(f"[+] {len(shared_inputs)} pairs ready in shared memory.")
    return shared_inputs, shared_targets
