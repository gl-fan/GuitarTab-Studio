from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

from .audio_utils import save_wav

logger = logging.getLogger(__name__)

_DEMUCS_MODEL = None
_DEMUCS_DEVICE: Optional[str] = None


def get_compute_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_gpu_info() -> dict:
    cuda_ok = torch.cuda.is_available()
    info = {
        "cuda_available": cuda_ok,
        "device": "cuda" if cuda_ok else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
        "vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
            if cuda_ok
            else 0.0
        ),
    }
    return info


def _load_demucs_model(model_name: str = "htdemucs_6s"):
    global _DEMUCS_MODEL, _DEMUCS_DEVICE
    device = get_compute_device()
    if _DEMUCS_MODEL is None or _DEMUCS_DEVICE != device:
        from demucs.pretrained import get_model

        logger.info("Loading Demucs model %s on %s...", model_name, device)
        model = get_model(model_name)
        model.to(device)
        model.eval()
        _DEMUCS_MODEL = model
        _DEMUCS_DEVICE = device
    return _DEMUCS_MODEL, _DEMUCS_DEVICE


def separate_guitar_stem(
    input_wav: Path,
    output_dir: Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Tuple[Path, Path]:
    """Separate full-mix audio into `guitar.wav` and `backing.wav` using Demucs htdemucs_6s."""
    from demucs.apply import apply_model

    if progress_cb:
        progress_cb(20, "正在加载 Demucs 6轨吉他分离模型 (htdemucs_6s)...")

    model, device = _load_demucs_model("htdemucs_6s")
    target_sr = int(model.samplerate)

    wav_np, sr = sf.read(str(input_wav), dtype="float32", always_2d=True)
    # wav_np shape: [samples, channels] -> [channels, samples]
    if wav_np.shape[1] == 1:
        wav_np = np.repeat(wav_np, 2, axis=1)
    elif wav_np.shape[1] > 2:
        wav_np = wav_np[:, :2]

    if sr != target_sr:
        import librosa

        ch0 = librosa.resample(wav_np[:, 0], orig_sr=sr, target_sr=target_sr)
        ch1 = librosa.resample(wav_np[:, 1], orig_sr=sr, target_sr=target_sr)
        wav_np = np.stack([ch0, ch1], axis=1)

    if progress_cb:
        dev_label = "GPU CUDA" if device == "cuda" else "CPU"
        progress_cb(32, f"正在使用 {dev_label} 分离吉他音轨与伴奏...")

    mix = torch.from_numpy(wav_np.T).float()  # [2, T]
    ref = mix.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std() + 1e-8
    mix_norm = (mix - ref_mean) / ref_std

    with torch.no_grad():
        sources = apply_model(
            model,
            mix_norm.unsqueeze(0).to(device),
            shifts=1,
            split=True,
            overlap=0.25,
            progress=False,
            device=device,
        )[0]  # [num_sources, 2, T]

    sources = sources.cpu() * ref_std + ref_mean
    source_names = list(model.sources)  # ['drums', 'bass', 'other', 'vocals', 'guitar', 'piano']

    if "guitar" in source_names:
        guitar_idx = source_names.index("guitar")
        guitar_tensor = sources[guitar_idx]
        backing_tensor = sum(
            sources[i] for i in range(len(source_names)) if i != guitar_idx
        )
    else:
        # Fallback if a 4-stem model were ever used
        other_idx = source_names.index("other")
        guitar_tensor = sources[other_idx]
        backing_tensor = sum(
            sources[i] for i in range(len(source_names)) if i != other_idx
        )

    guitar_path = output_dir / "guitar.wav"
    backing_path = output_dir / "backing.wav"

    save_wav(guitar_path, guitar_tensor.numpy().T, target_sr)
    save_wav(backing_path, backing_tensor.numpy().T, target_sr)

    if device == "cuda":
        torch.cuda.empty_cache()

    if progress_cb:
        progress_cb(52, "吉他音轨分离完成")

    return guitar_path, backing_path
