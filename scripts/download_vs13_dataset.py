#!/usr/bin/env python3
"""Automated Downloader for Complete VS13 Benchmark Dataset.

Downloads and extracts all 13 official vehicle archives from
http://slobodan.ucg.ac.me/science/vs13/ directly into data/VS13/.
Saves disk space by extracting and removing each zip file immediately.
"""

import json
import logging
import os
import shutil
import sys
import time
import urllib.request
import zipfile

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("VS13Downloader")

BASE_URL = "http://slobodan.ucg.ac.me/science/vs13/video+annotations/"
VS13_DIR = "data/VS13"
STATUS_FILE = "outputs/vs13_download_status.json"

# All 13 vehicles with approx size in MB
ALL_VEHICLES = [
    {"name": "Mazda3", "model": "Mazda 3 Skyactive", "zip": "Mazda3.zip", "size_mb": 1118},
    {"name": "Peugeot208", "model": "Peugeot 208", "zip": "Peugeot208.zip", "size_mb": 985},
    {"name": "CitroenC4Picasso", "model": "Citroen C4 Picasso", "zip": "CitroenC4Picasso.zip", "size_mb": 815},
    {"name": "KiaSportage", "model": "Kia Sportage", "zip": "KiaSportage.zip", "size_mb": 1140},
    {"name": "MercedesAMG550", "model": "Mercedes AMG 550", "zip": "MercedesAMG550.zip", "size_mb": 1052},
    {"name": "MercedesGLA", "model": "Mercedes GLA 200D", "zip": "MercedesGLA.zip", "size_mb": 1176},
    {"name": "NissanQashqai", "model": "Nissan Qashqai", "zip": "NissanQashqai.zip", "size_mb": 1028},
    {"name": "OpelInsignia", "model": "Opel Insignia", "zip": "OpelInsignia.zip", "size_mb": 959},
    {"name": "Peugeot3008", "model": "Peugeot 3008", "zip": "Peugeot3008.zip", "size_mb": 1088},
    {"name": "Peugeot307", "model": "Peugeot 307", "zip": "Peugeot307.zip", "size_mb": 1028},
    {"name": "RenaultCaptur", "model": "Renault Captur", "zip": "RenaultCaptur.zip", "size_mb": 1139},
    {"name": "RenaultScenic", "model": "Renault Scenic", "zip": "RenaultScenic.zip", "size_mb": 1231},
    {"name": "VWPassat", "model": "VW Passat B7", "zip": "VWPassat.zip", "size_mb": 1199},
]


def update_status(status_data):
    os.makedirs(os.path.dirname(STATUS_FILE), exist_ok=True)
    with open(STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(status_data, f, indent=2)


def is_vehicle_already_downloaded(vehicle_name: str) -> bool:
    if not os.path.exists(VS13_DIR):
        return False
    # Check for at least 8 mp4 files starting with this vehicle name
    files = [f for f in os.listdir(VS13_DIR) if f.lower().startswith(vehicle_name.lower()) and f.lower().endswith(".mp4")]
    return len(files) >= 8


def download_with_progress(url: str, output_path: str):
    logger.info("Downloading %s ...", url)
    chunk_size = 1024 * 1024  # 1MB
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(output_path, "wb") as out_file:
        total_size = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        t0 = time.time()
        last_log = t0
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last_log >= 5.0 or downloaded >= total_size:
                pct = (downloaded / total_size * 100) if total_size else 0
                spd = (downloaded / (1024 * 1024)) / (now - t0) if (now - t0) > 0 else 0
                logger.info("Progress: %.1f%% (%.1f / %.1f MB) at %.2f MB/s",
                            pct, downloaded / (1024 * 1024), total_size / (1024 * 1024), spd)
                last_log = now


def extract_and_clean(zip_path: str, target_dir: str):
    logger.info("Extracting %s into %s ...", zip_path, target_dir)
    extracted_count = 0
    with zipfile.ZipFile(zip_path, "r") as z:
        for member in z.namelist():
            fname = os.path.basename(member)
            if not fname:
                continue
            lower_name = fname.lower()
            if lower_name.endswith(".mp4") or lower_name.endswith(".txt"):
                out_path = os.path.join(target_dir, fname)
                with z.open(member) as source, open(out_path, "wb") as target:
                    shutil.copyfileobj(source, target)
                extracted_count += 1
    logger.info("Extracted %d video/annotation files.", extracted_count)
    if os.path.exists(zip_path):
        os.remove(zip_path)
        logger.info("Removed temporary zip archive %s to preserve disk space.", zip_path)
    return extracted_count


def main():
    os.makedirs(VS13_DIR, exist_ok=True)
    temp_zip_dir = "data/temp_downloads"
    os.makedirs(temp_zip_dir, exist_ok=True)

    total_vehicles = len(ALL_VEHICLES)
    logger.info("=== Starting Full VS13 Dataset Download (Total: %d Vehicles) ===", total_vehicles)

    for idx, v in enumerate(ALL_VEHICLES):
        vname = v["name"]
        if is_vehicle_already_downloaded(vname):
            logger.info("[%d/%d] %s (%s) is already downloaded. Skipping.", idx + 1, total_vehicles, vname, v["model"])
            continue

        url = BASE_URL + v["zip"]
        zip_local = os.path.join(temp_zip_dir, v["zip"])

        update_status({
            "status": "downloading",
            "current_vehicle": vname,
            "current_model": v["model"],
            "vehicle_index": idx + 1,
            "total_vehicles": total_vehicles,
            "archive_size_mb": v["size_mb"],
        })

        try:
            download_with_progress(url, zip_local)
            extract_and_clean(zip_local, VS13_DIR)
        except Exception as e:
            logger.error("Error processing %s: %s", vname, e)
            if os.path.exists(zip_local):
                os.remove(zip_local)

    if os.path.exists(temp_zip_dir):
        shutil.rmtree(temp_zip_dir, ignore_errors=True)

    # Final summary count
    total_mp4 = len([f for f in os.listdir(VS13_DIR) if f.lower().endswith(".mp4")])
    logger.info("=== VS13 Complete Dataset Download Finished ===")
    logger.info("Total MP4 videos available in %s: %d", VS13_DIR, total_mp4)

    update_status({
        "status": "completed",
        "total_vehicles": total_vehicles,
        "total_mp4_videos": total_mp4,
        "location": VS13_DIR,
    })


if __name__ == "__main__":
    main()
