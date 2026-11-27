from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Optional, Tuple
from urllib.parse import urlparse

from .audio_utils import find_ffmpeg_binary


def _sanitize_title(title: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", (title or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._")
    return cleaned[:90] if cleaned else "online_media"


def validate_media_url(url: str) -> str:
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("请输入有效的 http:// 或 https:// 音视频链接")
    return url


def download_media_from_url(
    url: str,
    output_dir: Path,
    download_video: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Tuple[Path, str]:
    """Download audio or video from Bilibili/YouTube/direct URL via yt-dlp.

    Returns (downloaded_file_path, display_filename).
    """
    import yt_dlp

    url = validate_media_url(url)
    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_path = find_ffmpeg_binary("ffmpeg")
    ffmpeg_dir = str(Path(ffmpeg_path).parent)

    if progress_cb:
        progress_cb(4, "正在解析在线链接元数据...")

    def _hook(d: dict) -> None:
        if not progress_cb:
            return
        status = d.get("status")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            if total > 0:
                frac = min(1.0, downloaded / total)
                pct = 5 + int(frac * 10)  # maps 0..100% download -> 5..15% overall progress
                progress_cb(pct, f"正在下载在线媒体 ({int(frac * 100)}%)...")
            else:
                progress_cb(9, "正在下载在线媒体流...")
        elif status == "finished":
            progress_cb(15, "下载完成，正在封装音视频...")

    outtmpl = str(output_dir / "downloaded.%(ext)s")

    if download_video:
        # Prefer <=720p H.264/MP4 video + best audio for fast download & browser playback
        fmt = (
            "bestvideo[height<=720][vcodec^=avc1]+bestaudio[ext=m4a]/"
            "bestvideo[height<=720]+bestaudio/"
            "best[height<=720]/best"
        )
    else:
        fmt = "bestaudio/best"

    ydl_opts = {
        "format": fmt,
        "outtmpl": outtmpl,
        "ffmpeg_location": ffmpeg_dir,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": 20,
        "progress_hooks": [_hook],
        "http_headers": {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/128.0.0.0 Safari/537.36"
            )
        },
    }
    if download_video:
        ydl_opts["merge_output_format"] = "mp4"

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if not info:
                raise RuntimeError("未能解析到可下载的音视频内容")
            # Handle single-entry playlist wrapper if any
            if "entries" in info and info["entries"]:
                info = info["entries"][0]
            title = _sanitize_title(info.get("title") or info.get("id") or "online_media")
    except Exception as exc:
        raise RuntimeError(f"在线链接下载失败: {exc}") from exc

    # Locate the actual downloaded output file
    candidates = [
        p
        for p in output_dir.glob("downloaded.*")
        if p.is_file() and not p.name.endswith((".part", ".ytdl", ".temp"))
    ]
    if not candidates:
        raise RuntimeError("下载未生成有效媒体文件，请检查链接是否公开可访问。")

    # Prefer merged .mp4 if present, otherwise largest file
    candidates.sort(key=lambda p: (p.suffix.lower() == ".mp4", p.stat().st_size), reverse=True)
    downloaded_path = candidates[0]
    display_name = f"{title}{downloaded_path.suffix.lower()}"
    return downloaded_path, display_name
