"""Frame-aligned RGB PSNR and FFmpeg SSIM with explicit video gates."""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import tempfile

from src.reconstruction.budget import video_info


def similarity(reference, prediction):
    expected, actual = video_info(reference), video_info(prediction)
    if expected is None or actual != expected:
        raise ValueError("Video dimensions, frame rate and decoded frame count must match")
    with tempfile.TemporaryDirectory(prefix="omni4d-video-") as directory:
        rows = {}
        for metric in ("psnr", "ssim"):
            stats = Path(directory) / (metric + ".log")
            graph = (f"[0:v]setpts=PTS-STARTPTS,format=gbrp[a];"
                     f"[1:v]setpts=PTS-STARTPTS,format=gbrp[b];"
                     f"[a][b]{metric}=stats_file={stats}:shortest=1")
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
                            "-filter_complex_threads", "1", "-i", str(reference), "-i", str(prediction),
                            "-filter_complex", graph, "-an", "-fps_mode", "passthrough",
                            "-f", "null", "-"], check=True, capture_output=True, timeout=3600)
            rows[metric] = stats.read_text().splitlines()
    psnr = [re.search(r"mse_avg:(\S+).*?psnr_avg:(\S+)", line).groups() for line in rows["psnr"]]
    ssim = [float(re.search(r"All:(\S+)", line).group(1)) for line in rows["ssim"]]
    if len(psnr) != expected[2] or len(ssim) != expected[2]:
        raise ValueError("Metric frame counts differ from the reference")
    mse = sum(float(pair[0]) for pair in psnr) / len(psnr)
    values = [min(100.0, float(pair[1])) for pair in psnr]
    if any(not math.isfinite(value) for value in (*values, *ssim, mse)):
        raise ValueError("Non-finite video metric")
    return {"psnr_rgb_db_mean": sum(values) / len(values),
            "psnr_rgb_db_global_mse": 100.0 if mse == 0 else min(100.0, 10 * math.log10(255**2 / mse)),
            "ssim_rgb_mean": sum(ssim) / len(ssim), "video_similarity_frames": len(ssim),
            "video_similarity_protocol": "ffmpeg-gbrp-aligned-v1-cap100"}
