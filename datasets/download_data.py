"""
Dataset Downloader for MVTec and VisA
====================================
Downloads and extracts MVTec Anomaly Detection and VisA benchmark datasets
along with their foreground mask packages.
"""

import os
import tarfile
import zipfile
import shutil
import argparse
import subprocess


def download_and_extract(url: str, dest_path: str, ext_name: str, archive_format: str = "tar"):
    os.makedirs(dest_path, exist_ok=True)
    filepath = os.path.join(dest_path, ext_name)

    if not os.path.exists(filepath):
        print(f"Downloading {ext_name} ...")
        # Try gdown or curl via subprocess
        try:
            res = subprocess.run(["gdown", url, "-O", filepath], capture_output=True)
            exit_code = res.returncode
        except FileNotFoundError:
            exit_code = 1

        if exit_code != 0 or not os.path.exists(filepath):
            print("gdown failed, falling back to curl...")
            subprocess.run(["curl", "-L", url, "-o", filepath], check=True)
        print("Download finished.")
    else:
        print(f"Archive {ext_name} already downloaded.")

    print(f"Extracting {ext_name} ...")
    if archive_format == "tar":
        with tarfile.open(filepath, "r:*") as tar:
            try:
                tar.extractall(dest_path, filter="data")
            except TypeError:
                # Python < 3.12 compatibility
                tar.extractall(dest_path)
    elif archive_format == "zip":
        with zipfile.ZipFile(filepath, "r") as zip_ref:
            zip_ref.extractall(dest_path)
    print("Extraction complete.")

    if os.path.exists(filepath):
        os.remove(filepath)


def download_dataset(dataset_name: str, data_root: str = "data"):
    dataset_name = dataset_name.lower()
    os.makedirs(data_root, exist_ok=True)

    if dataset_name == "mvtec":
        final_root = os.path.join(data_root, "MVTec")
        if os.path.exists(final_root):
            print(f"MVTec dataset already exists at {final_root}. Skipping.")
        else:
            mvtec_url = "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938113-1629952094/mvtec_anomaly_detection.tar.xz"
            download_and_extract(mvtec_url, final_root, "mvtec.tar", "tar")

        fg_zip_url = "https://drive.google.com/uc?export=download&id=18Ml7zpIw47wWhlV9OLYl3pWPeQTK1QiI"
        temp_fg_path = os.path.join(final_root, "temp_fg")
        if not os.path.exists(temp_fg_path):
            download_and_extract(fg_zip_url, temp_fg_path, "MVTec_FG.zip", archive_format="zip")

        if os.path.exists(temp_fg_path):
            for class_name in os.listdir(temp_fg_path):
                src = os.path.join(temp_fg_path, class_name)
                dst = os.path.join(final_root, class_name, "train", "foreground_mask")
                if not os.path.exists(dst) and os.path.isdir(src):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.move(src, dst)
            shutil.rmtree(temp_fg_path, ignore_errors=True)

    elif dataset_name == "visa":
        final_root = os.path.join(data_root, "VisA")
        if os.path.exists(final_root):
            print(f"VisA dataset already exists at {final_root}. Skipping.")
        else:
            visa_url = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
            download_and_extract(visa_url, final_root, "visa.tar", "tar")

        fg_zip_url = "https://drive.google.com/uc?export=download&id=1c4oLDSiuhmejGspI17TtgaggLSlNL-Pi"
        temp_fg_path = os.path.join(final_root, "temp_fg")
        if not os.path.exists(temp_fg_path):
            download_and_extract(fg_zip_url, temp_fg_path, "VisA_FG.zip", archive_format="zip")

        if os.path.exists(temp_fg_path):
            for class_name in os.listdir(temp_fg_path):
                src = os.path.join(temp_fg_path, class_name)
                dst = os.path.join(final_root, class_name, "Data", "Images", "foreground_mask")
                if not os.path.exists(dst) and os.path.isdir(src):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.move(src, dst)
            shutil.rmtree(temp_fg_path, ignore_errors=True)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Must be 'mvtec' or 'visa'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download VisA or MVTec datasets")
    parser.add_argument("--dataset", type=str, required=True, choices=["mvtec", "visa"])
    parser.add_argument("--data_dir", type=str, default="data")
    args = parser.parse_args()
    download_dataset(args.dataset, args.data_dir)
