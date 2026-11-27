from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Optional

from .schemas import RawNote

logger = logging.getLogger(__name__)

_BP_MODEL = None


def _get_basic_pitch_model():
    """Load Spotify Basic Pitch using ONNX Runtime (fast, lightweight, no TensorFlow needed)."""
    global _BP_MODEL
    if _BP_MODEL is not None:
        return _BP_MODEL

    import basic_pitch
    from basic_pitch.inference import Model

    pkg_dir = Path(basic_pitch.__file__).resolve().parent
    onnx_candidates = list(pkg_dir.rglob("*.onnx"))
    if onnx_candidates:
        model_path = str(onnx_candidates[0])
        logger.info("Loading Basic Pitch ONNX model: %s", model_path)
        _BP_MODEL = Model(model_path)
    else:
        from basic_pitch import ICASSP_2022_MODEL_PATH

        logger.info("Loading Basic Pitch default model: %s", ICASSP_2022_MODEL_PATH)
        _BP_MODEL = Model(ICASSP_2022_MODEL_PATH)

    return _BP_MODEL


def transcribe_guitar_audio(
    wav_path: Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> List[RawNote]:
    """Run polyphonic AMT on guitar audio and return raw note events with confidence scores.

    Uses permissive thresholds here so the user can dynamically tune confidence /
    simplification in the UI without re-running neural inference.
    """
    from basic_pitch.inference import predict

    if progress_cb:
        progress_cb(72, "正在运行多音音频转谱模型 (Basic Pitch)...")

    model = _get_basic_pitch_model()
    _, _, note_events = predict(
        audio_path=str(wav_path),
        model_or_model_path=model,
        onset_threshold=0.40,
        frame_threshold=0.22,
        minimum_note_length=45.0,
        minimum_frequency=70.0,   # ~D2 (covers Drop D & standard guitar)
        maximum_frequency=1500.0,  # ~F#6 (covers 22nd fret high E)
        multiple_pitch_bends=False,
        melodia_trick=True,
    )

    raw_notes: List[RawNote] = []
    for ev in note_events:
        # note_events tuples: (start_time_s, end_time_s, pitch_midi, amplitude, pitch_bends)
        start_s = float(ev[0])
        end_s = float(ev[1])
        pitch = int(ev[2])
        amp = float(ev[3])
        if end_s <= start_s:
            continue
        amp_clamped = max(0.05, min(1.0, amp))
        raw_notes.append(
            RawNote(
                start=round(start_s, 4),
                end=round(end_s, 4),
                pitch=pitch,
                velocity=round(amp_clamped, 3),
                confidence=round(amp_clamped, 3),
            )
        )

    raw_notes.sort(key=lambda n: (n.start, n.pitch))

    if progress_cb:
        progress_cb(86, f"音符转录完成，检测到 {len(raw_notes)} 个原始音符事件")

    return raw_notes
