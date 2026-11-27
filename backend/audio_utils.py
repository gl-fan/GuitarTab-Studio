from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".flv", ".m4v", ".wmv"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma"}
BROWSER_PLAYABLE_VIDEO = {".mp4", ".webm"}


def find_ffmpeg_binary(name: str = "ffmpeg") -> str:
    """Locate ffmpeg or ffprobe on PATH or common Windows WinGet install locations."""
    found = shutil.which(name)
    if found:
        return found

    exe = f"{name}.exe" if os.name == "nt" and not name.endswith(".exe") else name
    local_app = os.environ.get("LOCALAPPDATA", "")
    search_patterns = [
        os.path.join(local_app, "Microsoft", "WinGet", "Packages", "*FFmpeg*", "**", "bin", exe),
        os.path.join(local_app, "Microsoft", "WinGet", "Links", exe),
        os.path.join("C:\\", "ffmpeg*", "bin", exe),
        os.path.join("C:\\", "Program Files", "ffmpeg*", "bin", exe),
        os.path.join("C:\\", "ProgramData", "chocolatey", "bin", exe),
    ]
    for pattern in search_patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]

    raise RuntimeError(
        f"未找到 {name} 可执行文件。请确认 FFmpeg 已正确安装并加入系统 PATH。"
    )


def has_video_stream(media_path: Path) -> bool:
    """Return True if the file contains a video stream (excluding album art images)."""
    if media_path.suffix.lower() not in VIDEO_EXTENSIONS:
        return False
    try:
        ffprobe = find_ffmpeg_binary("ffprobe")
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_type,disposition",
            "-of",
            "default=noprint_wrappers=1",
            str(media_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return "codec_type=video" in res.stdout and "attached_pic=1" not in res.stdout
    except Exception:
        return media_path.suffix.lower() in VIDEO_EXTENSIONS


def extract_audio_to_wav(
    input_path: Path,
    output_wav: Path,
    sample_rate: int = 44100,
) -> float:
    """Extract and normalize audio from any audio/video file to 44.1kHz stereo WAV."""
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not output_wav.exists():
        raise RuntimeError(f"FFmpeg 音频提取失败: {proc.stderr[-600:]}")

    info = sf.info(str(output_wav))
    return float(info.duration)


def prepare_web_video(input_path: Path, output_mp4: Path) -> Optional[Path]:
    """Prepare a browser-playable video copy (direct copy for mp4/webm, fast transcode otherwise)."""
    if not has_video_stream(input_path):
        return None

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    ext = input_path.suffix.lower()

    if ext == ".mp4":
        shutil.copy2(input_path, output_mp4)
        return output_mp4

    ffmpeg = find_ffmpeg_binary("ffmpeg")
    # Try stream copy first if codecs are H.264/AAC compatible; fallback to fast H.264 transcode.
    transcode_cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "26",
        "-vf",
        "scale='min(960,iw)':-2",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.run(transcode_cmd, capture_output=True, text=True)
    if proc.returncode == 0 and output_mp4.exists():
        return output_mp4
    return None


def load_mono_audio(wav_path: Path, target_sr: int = 22050) -> Tuple[np.ndarray, int]:
    """Load WAV as mono float32 array resampled via librosa if needed."""
    import librosa

    y, sr = librosa.load(str(wav_path), sr=target_sr, mono=True)
    return y.astype(np.float32), int(sr)


def save_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Save float audio array safely with peak protection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio * (0.98 / peak)
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")
