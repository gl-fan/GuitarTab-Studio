from __future__ import annotations

import io
import subprocess
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.audio_utils import find_ffmpeg_binary
from backend.chord_detector import apply_capo_to_chords, detect_chords, recommend_capos
from backend.exporters import export_ascii_tab, export_midi_bytes, export_musicxml
from backend.main import app
from backend.schemas import (
    MeasureInfo,
    RawNote,
    StemsInfo,
    TUNING_PRESETS,
    TranscribeOptions,
    TranscriptionResult,
)
from backend.tab_solver import solve_guitar_tab


def synthesize_plucked_note(
    midi_pitch: int, duration_sec: float, sr: int = 44100, amplitude: float = 0.5
) -> np.ndarray:
    """Synthesize a rich acoustic guitar-like plucked note with natural harmonics & decay."""
    n_samples = int(duration_sec * sr)
    t = np.arange(n_samples, dtype=np.float32) / sr
    freq = 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))

    # Fundamental + natural guitar overtones with faster upper-harmonic decay
    sig = (
        1.00 * np.sin(2 * np.pi * freq * t) * np.exp(-2.2 * t)
        + 0.55 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-3.4 * t)
        + 0.30 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-5.0 * t)
        + 0.16 * np.sin(2 * np.pi * 4 * freq * t) * np.exp(-6.5 * t)
    )
    # Smooth 5ms attack envelope
    attack = min(int(0.005 * sr), n_samples)
    if attack > 1:
        sig[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    return (sig * amplitude).astype(np.float32)


def generate_test_guitar_wav(path: Path, sr: int = 44100) -> Path:
    """Generate an 8-second (4-measure @ 120 BPM) C -> G -> Am -> F guitar track."""
    # Chord voicings in standard guitar range
    chords = [
        [48, 52, 55, 60, 64],  # C major
        [43, 47, 50, 55, 59],  # G major
        [45, 52, 57, 60, 64],  # A minor
        [41, 48, 53, 57, 60],  # F major
    ]
    total_sec = 8.0
    audio = np.zeros(int(total_sec * sr), dtype=np.float32)

    for m_idx, pitches in enumerate(chords):
        m_start = m_idx * 2.0
        # Beat 1: strummed chord
        for i, p in enumerate(pitches):
            onset = int((m_start + i * 0.018) * sr)
            note = synthesize_plucked_note(p, 1.4, sr=sr, amplitude=0.22)
            end = min(len(audio), onset + len(note))
            audio[onset:end] += note[: end - onset]
        # Beat 3: arpeggio notes
        for j, p in enumerate(pitches[:3]):
            onset = int((m_start + 1.0 + j * 0.25) * sr)
            note = synthesize_plucked_note(p, 0.45, sr=sr, amplitude=0.25)
            end = min(len(audio), onset + len(note))
            audio[onset:end] += note[: end - onset]

    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak * 0.85

    stereo = np.stack([audio, audio], axis=1)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


def generate_test_mp4(wav_path: Path, mp4_path: Path) -> Path:
    """Mux a synthetic color test video stream with the guitar WAV into an MP4."""
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x111827:s=320x180:d=8:r=15",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"FFmpeg mux failed: {proc.stderr}"
    return mp4_path


def test_tab_solver_playability_and_capo():
    measures = [
        MeasureInfo(number=1, start=0.0, end=2.0, beats=4),
        MeasureInfo(number=2, start=2.0, end=4.0, beats=4),
    ]
    # Simultaneous C major chord + melodic run
    raw_notes = [
        RawNote(start=0.0, end=1.0, pitch=48, velocity=0.8, confidence=0.9),
        RawNote(start=0.01, end=1.0, pitch=52, velocity=0.8, confidence=0.9),
        RawNote(start=0.02, end=1.0, pitch=55, velocity=0.8, confidence=0.9),
        RawNote(start=0.03, end=1.0, pitch=60, velocity=0.8, confidence=0.9),
        RawNote(start=1.0, end=1.5, pitch=64, velocity=0.75, confidence=0.85),
        RawNote(start=1.5, end=2.0, pitch=67, velocity=0.75, confidence=0.85),
        RawNote(start=2.0, end=3.0, pitch=50, velocity=0.8, confidence=0.9),
        RawNote(start=2.01, end=3.0, pitch=57, velocity=0.8, confidence=0.9),
        RawNote(start=2.02, end=3.0, pitch=62, velocity=0.8, confidence=0.9),
    ]

    tab_notes = solve_guitar_tab(raw_notes, measures, bpm=120.0, tuning="standard", capo=0)
    assert len(tab_notes) == len(raw_notes)

    tuning_midi = list(TUNING_PRESETS["standard"]["midi"])
    # Verify exact pitch reconstruction for every note
    for tn in tab_notes:
        open_midi = tuning_midi[6 - tn.string]
        assert open_midi + tn.fret == tn.pitch
        assert 1 <= tn.string <= 6
        assert 0 <= tn.fret <= 20

    # Verify simultaneous chord notes occupy distinct strings
    first_chord = [tn for tn in tab_notes if tn.start < 0.05]
    assert len({tn.string for tn in first_chord}) == len(first_chord)

    # Verify Capo 2 shifts relative frets down properly
    tab_capo2 = solve_guitar_tab(raw_notes, measures, bpm=120.0, tuning="standard", capo=2)
    for tn in tab_capo2:
        open_midi = tuning_midi[6 - tn.string] + 2
        assert open_midi + tn.fret == tn.pitch
        assert tn.abs_fret == tn.fret + 2


def test_chord_detection_and_exporters(tmp_path: Path):
    wav_path = generate_test_guitar_wav(tmp_path / "c_g_am_f.wav")
    bpm, measures, chords = detect_chords(wav_path, duration=8.0, time_signature="4/4", capo=0)

    assert 80.0 <= bpm <= 160.0
    assert len(measures) >= 3
    assert len(chords) >= 3

    detected_names = [c.chord for c in chords]
    # Ensure at least 3 of the 4 synthesized chords (C, G, Am, F) are recognized
    hits = sum(1 for target in ("C", "G", "Am", "F") if target in detected_names)
    assert hits >= 3, f"Expected C/G/Am/F in {detected_names}"

    recs = recommend_capos(chords)
    assert len(recs) > 0
    assert recs[0].open_chord_ratio >= 0.5

    chords_capo2 = apply_capo_to_chords(chords, capo=2)
    assert all(c.diagram is not None for c in chords_capo2)

    # Test ASCII, MIDI, and MusicXML exports
    raw_notes = [
        RawNote(start=0.0, end=0.8, pitch=48, velocity=0.8, confidence=0.9),
        RawNote(start=0.01, end=0.8, pitch=52, velocity=0.8, confidence=0.9),
        RawNote(start=1.0, end=1.5, pitch=55, velocity=0.75, confidence=0.85),
    ]
    tab_notes = solve_guitar_tab(raw_notes, measures, bpm=bpm, tuning="standard", capo=0)
    res = TranscriptionResult(
        task_id="test123",
        filename="c_g_am_f.wav",
        is_video=False,
        mode="guitar_only",
        duration=8.0,
        bpm=bpm,
        time_signature="4/4",
        beats_per_measure=4,
        tuning="standard",
        tuning_name=str(TUNING_PRESETS["standard"]["name"]),
        tuning_labels=list(TUNING_PRESETS["standard"]["labels"]),
        tuning_midi=list(TUNING_PRESETS["standard"]["midi"]),
        capo=0,
        recommended_capos=recs[:4],
        measures=measures,
        chords=chords,
        notes=tab_notes,
        raw_note_count=len(raw_notes),
        stems=StemsInfo(),
        options=TranscribeOptions(mode="guitar_only", capo=0),
    )

    ascii_str = export_ascii_tab(res)
    assert "GuitarTab Studio" in ascii_str
    assert "e |" in ascii_str or "e|" in ascii_str

    midi_bytes = export_midi_bytes(res)
    pm = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes))
    assert len(pm.instruments) == 1
    assert len(pm.instruments[0].notes) == len(tab_notes)

    xml_str = export_musicxml(res)
    root = ET.fromstring(xml_str)
    assert root.tag == "score-partwise"
    assert "<sign>TAB</sign>" in xml_str
    assert "<string>" in xml_str
    assert "<fret>" in xml_str


def test_cuda_and_full_fastapi_video_pipeline(tmp_path: Path):
    import torch

    assert torch.cuda.is_available(), "CUDA GPU should be available on RTX 3070 Ti"

    wav_path = generate_test_guitar_wav(tmp_path / "demo_guitar.wav")
    mp4_path = generate_test_mp4(wav_path, tmp_path / "demo_guitar.mp4")

    client = TestClient(app)

    # 1. Check system info
    sys_resp = client.get("/api/system")
    assert sys_resp.status_code == 200
    sys_data = sys_resp.json()
    assert sys_data["gpu"]["cuda_available"] is True
    assert sys_data["ffmpeg_ok"] is True

    # 2. Upload real MP4 video in full_mix mode (exercises FFmpeg + Demucs GPU + Basic Pitch + DP Tab Solver)
    with mp4_path.open("rb") as f:
        resp = client.post(
            "/api/transcribe",
            files={"file": ("demo_guitar.mp4", f, "video/mp4")},
            data={
                "mode": "full_mix",
                "tuning": "standard",
                "capo": "-1",
                "time_signature": "4/4",
            },
        )
    assert resp.status_code == 200, resp.text
    task_id = resp.json()["task_id"]

    # 3. Poll until completion (timeout 240s to allow initial model download if not cached)
    deadline = time.time() + 240
    status_data = None
    while time.time() < deadline:
        r = client.get(f"/api/tasks/{task_id}")
        assert r.status_code == 200
        status_data = r.json()
        if status_data["status"] in ("completed", "failed"):
            break
        time.sleep(1.5)

    assert status_data is not None
    assert status_data["status"] == "completed", f"Task failed: {status_data.get('error')}"

    result = status_data["result"]
    assert result["is_video"] is True
    assert len(result["notes"]) > 0
    assert len(result["chords"]) > 0
    assert result["stems"]["guitar"] is not None
    assert result["stems"]["backing"] is not None
    assert result["stems"]["video"] is not None

    # 4. Instant recalculation with Capo 2 and Drop D
    recalc_resp = client.post(
        f"/api/tasks/{task_id}/recalculate",
        json={
            "tuning": "drop_d",
            "capo": 2,
            "time_signature": "4/4",
            "min_note_duration_ms": 60,
            "confidence_threshold": 0.30,
            "simplify": True,
        },
    )
    assert recalc_resp.status_code == 200
    recalc_data = recalc_resp.json()
    assert recalc_data["tuning"] == "drop_d"
    assert recalc_data["capo"] == 2

    # 5. Verify media streaming and all 3 export endpoints
    for stem in ("original", "guitar", "backing", "video"):
        mr = client.get(f"/api/tasks/{task_id}/media/{stem}")
        assert mr.status_code == 200
        assert len(mr.content) > 1000

    for fmt in ("ascii", "midi", "musicxml"):
        er = client.get(f"/api/tasks/{task_id}/export/{fmt}")
        assert er.status_code == 200
        assert len(er.content) > 100

    # 6. Clean up test task
    del_resp = client.delete(f"/api/tasks/{task_id}")
    assert del_resp.status_code == 200
