#!/usr/bin/env python3
"""Automated VS13 Dataset Video Extractor via HTTP Range Streaming.

Downloads individual pass-by videos and ground-truth speed annotations
from http://slobodan.ucg.ac.me/science/vs13/ without needing to download
the entire 15+ GB dataset.
"""

import os
import struct
import sys
import time
import urllib.request
import zlib
from typing import Dict, List, Optional, Tuple

BASE_URL = "http://slobodan.ucg.ac.me/science/vs13/"

ZIP_FILES = [
    "video+annotations/Peugeot208.zip",
    "video+annotations/Mazda3.zip",
    "video+annotations/RenaultCaptur.zip",
    "video+annotations/CitroenC4Picasso.zip",
    "video+annotations/VWPassat.zip",
    "video+annotations/OpelInsignia.zip",
    "video+annotations/KiaSportage.zip",
    "video+annotations/MercedesGLA.zip",
    "video+annotations/NissanQashqai.zip",
    "video+annotations/Peugeot3008.zip",
    "video+annotations/Peugeot307.zip",
    "video+annotations/RenaultScenic.zip",
    "video+annotations/MercedesAMG550.zip",
]


class VS13RemoteArchive:
    def __init__(self, zip_rel_path: str):
        self.zip_rel_path = zip_rel_path
        self.url = BASE_URL + urllib.parse.quote(zip_rel_path)
        self.total_size = self._get_content_length()
        self.entries: Dict[str, Dict] = {}
        self._parse_central_directory()

    def _get_content_length(self) -> int:
        req = urllib.request.Request(self.url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return int(r.headers.get("Content-Length", 0))

    def _parse_central_directory(self) -> None:
        tail_size = min(65536, self.total_size)
        req = urllib.request.Request(
            self.url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Range": f"bytes={self.total_size - tail_size}-{self.total_size - 1}",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            tail_data = resp.read()

        eocd_pos = tail_data.rfind(b"PK\x05\x06")
        if eocd_pos == -1:
            raise RuntimeError(f"EOCD signature not found in {self.zip_rel_path}")

        cd_size, cd_offset = struct.unpack("<II", tail_data[eocd_pos + 12 : eocd_pos + 20])
        req2 = urllib.request.Request(
            self.url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}",
            },
        )
        with urllib.request.urlopen(req2, timeout=15) as resp2:
            cd_data = resp2.read()

        pos = 0
        while pos < len(cd_data):
            if cd_data[pos : pos + 4] != b"PK\x01\x02":
                break
            comp_size, uncomp_size = struct.unpack("<II", cd_data[pos + 20 : pos + 28])
            fname_len, extra_len, comment_len = struct.unpack("<HHH", cd_data[pos + 28 : pos + 34])
            local_offset = struct.unpack("<I", cd_data[pos + 42 : pos + 46])[0]
            fname = cd_data[pos + 46 : pos + 46 + fname_len].decode("utf-8", errors="ignore")

            self.entries[fname] = {
                "comp_size": comp_size,
                "uncomp_size": uncomp_size,
                "local_offset": local_offset,
            }
            pos += 46 + fname_len + extra_len + comment_len

    def extract_file(self, filename: str, output_path: str, progress_callback=None) -> None:
        entry = self.entries.get(filename)
        if not entry:
            raise KeyError(f"File {filename} not found in archive")

        local_off = entry["local_offset"]
        comp_size = entry["comp_size"]

        # Read local header to get filename + extra length
        req_hdr = urllib.request.Request(
            self.url,
            headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={local_off}-{local_off + 64}"},
        )
        with urllib.request.urlopen(req_hdr, timeout=15) as resp_h:
            hdr_bytes = resp_h.read()

        flen, elen = struct.unpack("<HH", hdr_bytes[26:30])
        data_start = local_off + 30 + flen + elen
        data_end = data_start + comp_size - 1

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        req_data = urllib.request.Request(
            self.url,
            headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={data_start}-{data_end}"},
        )

        with urllib.request.urlopen(req_data, timeout=30) as resp_d:
            decompressor = zlib.decompressobj(-15)
            with open(output_path, "wb") as out_f:
                downloaded = 0
                chunk_size = 128 * 1024
                while True:
                    chunk = resp_d.read(chunk_size)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    out_f.write(decompressor.decompress(chunk))
                    if progress_callback:
                        progress_callback(downloaded, comp_size)
                out_f.write(decompressor.flush())


def download_vs13_sample_videos(target_count: int = 5, output_dir: str = "data/VS13") -> List[Dict]:
    os.makedirs(output_dir, exist_ok=True)
    results = []

    print(f"=== Starting VS13 Range Extraction (Target: {target_count} videos) ===")
    for zip_name in ZIP_FILES:
        if len(results) >= target_count:
            break
        print(f"\nAccessing remote archive: {zip_name}...")
        try:
            archive = VS13RemoteArchive(zip_name)
        except Exception as e:
            print(f"Failed to access {zip_name}: {e}")
            continue

        # Get all MP4 files
        mp4_files = sorted([f for f in archive.entries.keys() if f.lower().endswith(".mp4")])
        print(f"Found {len(mp4_files)} MP4 videos in {zip_name}.")

        for mp4_file in mp4_files:
            if len(results) >= target_count:
                break

            base_name = os.path.basename(mp4_file)
            txt_file = mp4_file.rsplit(".", 1)[0] + ".txt"

            out_mp4 = os.path.join(output_dir, base_name)
            out_txt = os.path.join(output_dir, os.path.basename(txt_file))

            # Check if annotation exists
            speed_val = None
            if txt_file in archive.entries:
                try:
                    archive.extract_file(txt_file, out_txt)
                    with open(out_txt, "r", encoding="utf-8") as f:
                        parts = f.read().strip().split()
                        if parts:
                            speed_val = float(parts[0])
                except Exception as e:
                    print(f"  Warning: could not read annotation {txt_file}: {e}")

            # Download video
            if not os.path.exists(out_mp4) or os.path.getsize(out_mp4) < 100000:
                print(f"  [{len(results)+1}/{target_count}] Downloading {base_name} (True Speed: {speed_val} km/h)...", end="", flush=True)
                t0 = time.time()
                try:
                    archive.extract_file(mp4_file, out_mp4)
                    dt = time.time() - t0
                    sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
                    print(f" Done ({sz_mb:.2f} MB in {dt:.1f}s, {sz_mb/dt:.2f} MB/s)")
                except Exception as e:
                    print(f" Error: {e}")
                    continue
            else:
                sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
                print(f"  [{len(results)+1}/{target_count}] Already cached: {base_name} ({sz_mb:.2f} MB, {speed_val} km/h)")

            results.append({
                "video_path": out_mp4,
                "annotation_path": out_txt,
                "true_speed_kmh": speed_val,
                "file_name": base_name,
            })

    print(f"\n=== Completed: Extracted {len(results)} videos to {output_dir} ===")
    return results


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/VS13"
    download_vs13_sample_videos(target_count=count, output_dir=out_dir)
