import argparse, os, subprocess, json
from pathlib import Path
from create_sample_datasets import create_sample_dataset  # reuse your sample creator

def download_sku110k(dest):
    repo = "https://github.com/eg4000/SKU110K_CVPR19.git"
    target = Path(dest)/"SKU110K_CVPR19"
    if target.exists():
        print("SKU110K repo already exists:", target)
        return target
    subprocess.run(["git","clone","--depth","1",repo,str(target)], check=True)
    return target

def convert_sku_to_caption(dataset_root, out_dir):
    # read SKU110K annotations (CSV / json) and create captions:
    # - compute count per-image or occupancy ratio -> map to "shelf full/half-empty/empty"
    # - write captions.json mapping image -> caption
    pass

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--create-sample', action='store_true')
    p.add_argument('--download-sku110k', action='store_true')
    p.add_argument('--data-dir', default="data")
    args = p.parse_args()
    if args.create_sample:
        create_sample_dataset()
    if args.download_sku110k:
        download_sku110k(args.data_dir)
        # convert => out_dir = data/processed
