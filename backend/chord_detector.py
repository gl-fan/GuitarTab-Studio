from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np

from .schemas import CapoRecommendation, ChordDiagram, ChordEvent, MeasureInfo

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Chord quality intervals relative to root
CHORD_QUALITIES: Dict[str, Tuple[List[int], List[float]]] = {
    "": ([0, 4, 7], [1.0, 0.82, 0.88]),
    "m": ([0, 3, 7], [1.0, 0.85, 0.88]),
    "7": ([0, 4, 7, 10], [1.0, 0.72, 0.78, 0.65]),
    "maj7": ([0, 4, 7, 11], [1.0, 0.72, 0.78, 0.65]),
    "m7": ([0, 3, 7, 10], [1.0, 0.75, 0.78, 0.65]),
    "sus4": ([0, 5, 7], [1.0, 0.75, 0.82]),
    "sus2": ([0, 2, 7], [1.0, 0.75, 0.82]),
}

# Common open/standard guitar chord diagrams: strings 6..1 (-1 = muted, 0 = open)
OPEN_CHORD_SHAPES: Dict[str, Tuple[List[int], int, float]] = {
    # chord_name: (frets [6..1], base_fret, difficulty 0.0=easiest..1.0=hardest)
    "C": ([-1, 3, 2, 0, 1, 0], 1, 0.15),
    "Cm": ([-1, 3, 5, 5, 4, 3], 3, 0.72),
    "C7": ([-1, 3, 2, 3, 1, 0], 1, 0.28),
    "Cmaj7": ([-1, 3, 2, 0, 0, 0], 1, 0.12),
    "Cm7": ([-1, 3, 5, 3, 4, 3], 3, 0.72),
    "Csus4": ([-1, 3, 3, 0, 1, 1], 1, 0.45),
    "Csus2": ([-1, 3, 0, 0, 1, 0], 1, 0.25),
    "D": ([-1, -1, 0, 2, 3, 2], 1, 0.12),
    "Dm": ([-1, -1, 0, 2, 3, 1], 1, 0.15),
    "D7": ([-1, -1, 0, 2, 1, 2], 1, 0.18),
    "Dmaj7": ([-1, -1, 0, 2, 2, 2], 1, 0.16),
    "Dm7": ([-1, -1, 0, 2, 1, 1], 1, 0.22),
    "Dsus4": ([-1, -1, 0, 2, 3, 3], 1, 0.15),
    "Dsus2": ([-1, -1, 0, 2, 3, 0], 1, 0.12),
    "E": ([0, 2, 2, 1, 0, 0], 1, 0.10),
    "Em": ([0, 2, 2, 0, 0, 0], 1, 0.05),
    "E7": ([0, 2, 0, 1, 0, 0], 1, 0.12),
    "Emaj7": ([0, 2, 1, 1, 0, 0], 1, 0.22),
    "Em7": ([0, 2, 0, 0, 0, 0], 1, 0.08),
    "Esus4": ([0, 2, 2, 2, 0, 0], 1, 0.15),
    "Esus2": ([0, 2, 4, 4, 0, 0], 1, 0.40),
    "F": ([1, 3, 3, 2, 1, 1], 1, 0.78),
    "Fm": ([1, 3, 3, 1, 1, 1], 1, 0.80),
    "F7": ([1, 3, 1, 2, 1, 1], 1, 0.80),
    "Fmaj7": ([-1, -1, 3, 2, 1, 0], 1, 0.20),
    "Fm7": ([1, 3, 1, 1, 1, 1], 1, 0.78),
    "Fsus4": ([1, 3, 3, 3, 1, 1], 1, 0.82),
    "Fsus2": ([-1, -1, 3, 0, 1, 1], 1, 0.42),
    "G": ([3, 2, 0, 0, 0, 3], 1, 0.12),
    "Gm": ([3, 5, 5, 3, 3, 3], 3, 0.75),
    "G7": ([3, 2, 0, 0, 0, 1], 1, 0.18),
    "Gmaj7": ([3, 2, 0, 0, 0, 2], 1, 0.22),
    "Gm7": ([3, 5, 3, 3, 3, 3], 3, 0.75),
    "Gsus4": ([3, 3, 0, 0, 1, 3], 1, 0.35),
    "Gsus2": ([3, 0, 0, 0, 3, 3], 1, 0.22),
    "A": ([-1, 0, 2, 2, 2, 0], 1, 0.12),
    "Am": ([-1, 0, 2, 2, 1, 0], 1, 0.10),
    "A7": ([-1, 0, 2, 0, 2, 0], 1, 0.12),
    "Amaj7": ([-1, 0, 2, 1, 2, 0], 1, 0.16),
    "Am7": ([-1, 0, 2, 0, 1, 0], 1, 0.12),
    "Asus4": ([-1, 0, 2, 2, 3, 0], 1, 0.14),
    "Asus2": ([-1, 0, 2, 2, 0, 0], 1, 0.10),
    "B": ([-1, 2, 4, 4, 4, 2], 2, 0.75),
    "Bm": ([-1, 2, 4, 4, 3, 2], 2, 0.65),
    "B7": ([-1, 2, 1, 2, 0, 2], 1, 0.32),
    "Bmaj7": ([-1, 2, 4, 3, 4, 2], 2, 0.78),
    "Bm7": ([-1, 2, 0, 2, 0, 2], 1, 0.30),
    "Bsus4": ([-1, 2, 4, 4, 5, 2], 2, 0.78),
    "Bsus2": ([-1, 2, 4, 4, 2, 2], 2, 0.68),
}


def parse_chord_name(chord_name: str) -> Tuple[Optional[int], str]:
    """Split a chord name into (root_pc 0..11, quality_suffix)."""
    if not chord_name or chord_name == "N":
        return None, ""
    if len(chord_name) >= 2 and chord_name[1] in ("#", "b"):
        root_str = chord_name[:2]
        qual = chord_name[2:]
    else:
        root_str = chord_name[:1]
        qual = chord_name[1:]

    enharmonic = {
        "Db": "C#",
        "D#": "Eb",
        "Gb": "F#",
        "G#": "Ab",
        "A#": "Bb",
    }
    root_str = enharmonic.get(root_str, root_str)
    if root_str not in NOTE_NAMES:
        return None, ""
    return NOTE_NAMES.index(root_str), qual


def transpose_chord_name(chord_name: str, semitones: int) -> str:
    """Transpose chord name by `semitones` (negative for capo shape)."""
    root_pc, qual = parse_chord_name(chord_name)
    if root_pc is None:
        return chord_name
    new_pc = (root_pc + semitones) % 12
    return f"{NOTE_NAMES[new_pc]}{qual}"


def get_chord_diagram(shape_name: str) -> Optional[ChordDiagram]:
    """Return a guitar chord diagram for any chord shape, generating barre shapes dynamically."""
    if not shape_name or shape_name == "N":
        return None
    if shape_name in OPEN_CHORD_SHAPES:
        frets, base_fret, _ = OPEN_CHORD_SHAPES[shape_name]
        return ChordDiagram(name=shape_name, frets=list(frets), base_fret=base_fret)

    root_pc, qual = parse_chord_name(shape_name)
    if root_pc is None:
        return None

    # Generate E-shape or A-shape movable barre chord
    e_fret = (root_pc - 4) % 12  # relative to low E (pc=4)
    a_fret = (root_pc - 9) % 12  # relative to A (pc=9)
    if e_fret == 0:
        e_fret = 12
    if a_fret == 0:
        a_fret = 12

    e_templates = {
        "": [0, 2, 2, 1, 0, 0],
        "m": [0, 2, 2, 0, 0, 0],
        "7": [0, 2, 0, 1, 0, 0],
        "maj7": [0, 2, 1, 1, 0, 0],
        "m7": [0, 2, 0, 0, 0, 0],
        "sus4": [0, 2, 2, 2, 0, 0],
        "sus2": [0, 2, 4, 4, 0, 0],
    }
    a_templates = {
        "": [-1, 0, 2, 2, 2, 0],
        "m": [-1, 0, 2, 2, 1, 0],
        "7": [-1, 0, 2, 0, 2, 0],
        "maj7": [-1, 0, 2, 1, 2, 0],
        "m7": [-1, 0, 2, 0, 1, 0],
        "sus4": [-1, 0, 2, 2, 3, 0],
        "sus2": [-1, 0, 2, 2, 0, 0],
    }

    if a_fret < e_fret and qual in a_templates:
        tpl = a_templates[qual]
        frets = [-1 if f < 0 else f + a_fret for f in tpl]
        return ChordDiagram(name=shape_name, frets=frets, base_fret=a_fret)

    tpl = e_templates.get(qual, e_templates[""])
    frets = [-1 if f < 0 else f + e_fret for f in tpl]
    return ChordDiagram(name=shape_name, frets=frets, base_fret=e_fret)


def _chord_difficulty(shape_name: str) -> float:
    if shape_name == "N":
        return 0.0
    if shape_name in OPEN_CHORD_SHAPES:
        return OPEN_CHORD_SHAPES[shape_name][2]
    return 0.85


def _build_chord_templates() -> Tuple[List[str], np.ndarray]:
    """Create normalized 12-dim templates for all chord candidates plus 'N' (no chord)."""
    labels: List[str] = ["N"]
    templates: List[np.ndarray] = [np.ones(12, dtype=np.float32) / np.sqrt(12.0)]

    for root in range(12):
        for qual, (intervals, weights) in CHORD_QUALITIES.items():
            vec = np.zeros(12, dtype=np.float32)
            for iv, w in zip(intervals, weights):
                vec[(root + iv) % 12] += w
            # Slight harmonic reinforcement on the fifth of the root
            vec[(root + 7) % 12] += 0.12
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
            labels.append(f"{NOTE_NAMES[root]}{qual}")
            templates.append(vec)

    return labels, np.stack(templates, axis=0)


def detect_beats_and_measures(
    y: np.ndarray,
    sr: int,
    duration: float,
    time_signature: str = "4/4",
) -> Tuple[float, List[float], List[MeasureInfo]]:
    """Detect tempo (BPM), beat grid, and measure boundaries."""
    beats_per_measure = {"4/4": 4, "3/4": 3, "6/8": 6}.get(time_signature, 4)

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, trim=False
    )

    if isinstance(tempo, np.ndarray):
        bpm = float(tempo[0]) if tempo.size > 0 else 120.0
    else:
        bpm = float(tempo) if tempo else 120.0

    # Keep BPM within natural guitar range
    if bpm < 50.0 or not np.isfinite(bpm):
        bpm = 110.0
    while bpm > 195.0:
        bpm /= 2.0
    while bpm < 55.0:
        bpm *= 2.0

    beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

    # Build a clean regular beat grid anchored to detected beats
    beat_dur = 60.0 / bpm
    if len(beat_times) < 4:
        first_beat = 0.0
        beat_times = []
        t = first_beat
        while t < duration:
            beat_times.append(t)
            t += beat_dur
    else:
        # Extend backward to 0 and forward to duration cleanly
        while beat_times[0] - beat_dur >= 0.0:
            beat_times.insert(0, max(0.0, beat_times[0] - beat_dur))
        if beat_times[0] > 0.15 * beat_dur:
            beat_times.insert(0, 0.0)
        while beat_times[-1] + beat_dur < duration:
            beat_times.append(beat_times[-1] + beat_dur)

    measures: List[MeasureInfo] = []
    idx = 0
    m_num = 1
    while idx < len(beat_times):
        start = float(beat_times[idx])
        next_idx = idx + beats_per_measure
        if next_idx < len(beat_times):
            end = float(beat_times[next_idx])
        else:
            end = max(duration, start + beat_dur * beats_per_measure)
        if end - start >= 0.15:
            measures.append(
                MeasureInfo(
                    number=m_num,
                    start=round(start, 4),
                    end=round(min(end, duration + 0.05), 4),
                    beats=beats_per_measure,
                )
            )
            m_num += 1
        idx = next_idx

    if not measures:
        measures.append(
            MeasureInfo(number=1, start=0.0, end=round(max(duration, 1.0), 4), beats=beats_per_measure)
        )

    return round(bpm, 1), beat_times, measures


def detect_chords(
    wav_path: Path,
    duration: float,
    time_signature: str = "4/4",
    capo: int = 0,
) -> Tuple[float, List[MeasureInfo], List[ChordEvent]]:
    """Detect tempo, measures, and Viterbi-smoothed guitar chord progression."""
    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    bpm, beat_times, measures = detect_beats_and_measures(
        y=y, sr=sr, duration=duration, time_signature=time_signature
    )

    # Harmonic component gives cleaner chord chroma
    y_harm = librosa.effects.harmonic(y, margin=2.0)
    tuning_offset = librosa.estimate_tuning(y=y_harm, sr=sr)
    chroma = librosa.feature.chroma_cqt(
        y=y_harm,
        sr=sr,
        hop_length=512,
        tuning=tuning_offset,
        bins_per_octave=36,
    )
    rms = librosa.feature.rms(y=y_harm, hop_length=512)[0]

    # Segment on half-measures (every 2 beats in 4/4, 3 beats in 6/8, or whole measure in 3/4)
    beats_per_measure = measures[0].beats if measures else 4
    sub_divs = 2 if beats_per_measure in (4, 6) else 1

    segments: List[Tuple[int, float, float, float]] = []  # (measure_num, beat_in_m, start, end)
    for m in measures:
        seg_dur = (m.end - m.start) / sub_divs
        for s in range(sub_divs):
            st = m.start + s * seg_dur
            en = m.start + (s + 1) * seg_dur
            beat_in_m = (s * beats_per_measure) / sub_divs
            segments.append((m.number, beat_in_m, st, en))

    if not segments:
        return bpm, measures, []

    labels, templates = _build_chord_templates()
    num_states = len(labels)
    num_segs = len(segments)

    # Emission score matrix: [num_segs, num_states]
    emissions = np.zeros((num_segs, num_states), dtype=np.float32)
    rms_median = float(np.median(rms)) if rms.size else 0.0
    silence_thresh = max(0.008, rms_median * 0.18)

    for i, (_, _, st, en) in enumerate(segments):
        f0 = int(librosa.time_to_frames(st, sr=sr, hop_length=512))
        f1 = max(f0 + 1, int(librosa.time_to_frames(en, sr=sr, hop_length=512)))
        f0 = min(f0, chroma.shape[1] - 1)
        f1 = min(f1, chroma.shape[1])

        seg_rms = float(np.mean(rms[f0:f1])) if f1 > f0 else 0.0
        if seg_rms < silence_thresh:
            emissions[i, 0] = 1.2
            emissions[i, 1:] = 0.0
            continue

        c_vec = np.mean(chroma[:, f0:f1], axis=1)
        norm = float(np.linalg.norm(c_vec))
        if norm < 1e-6:
            emissions[i, 0] = 1.0
            continue
        c_vec = c_vec / norm

        scores = templates @ c_vec
        # Slight preference for basic triads over extensions unless extension is clearly stronger
        for idx, lbl in enumerate(labels):
            if idx == 0:
                scores[idx] = 0.42  # baseline threshold for "no chord"
            elif lbl.endswith(("maj7", "m7", "7", "sus4", "sus2")):
                scores[idx] -= 0.045
        emissions[i] = scores

    # Viterbi decoding with self-transition bonus to suppress noisy flickering
    stay_bonus = 0.14
    dp = np.zeros_like(emissions)
    backptr = np.zeros((num_segs, num_states), dtype=np.int32)
    dp[0] = emissions[0]

    for t in range(1, num_segs):
        prev = dp[t - 1]
        best_prev_idx = int(np.argmax(prev))
        best_prev_val = float(prev[best_prev_idx])

        for s in range(num_states):
            stay_val = prev[s] + stay_bonus
            if stay_val >= best_prev_val:
                dp[t, s] = stay_val + emissions[t, s]
                backptr[t, s] = s
            else:
                dp[t, s] = best_prev_val + emissions[t, s]
                backptr[t, s] = best_prev_idx

    path = [0] * num_segs
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(num_segs - 2, -1, -1):
        path[t] = int(backptr[t + 1, path[t + 1]])

    # Merge consecutive identical chords
    raw_chords: List[ChordEvent] = []
    for i, state_idx in enumerate(path):
        lbl = labels[state_idx]
        if lbl == "N":
            continue
        m_num, beat_in_m, st, en = segments[i]
        conf = float(np.clip(emissions[i, state_idx], 0.0, 1.0))
        shape = transpose_chord_name(lbl, -capo)

        if raw_chords and raw_chords[-1].chord == lbl and abs(raw_chords[-1].end - st) < 0.08:
            raw_chords[-1].end = round(en, 4)
            raw_chords[-1].confidence = round(max(raw_chords[-1].confidence, conf), 3)
        else:
            raw_chords.append(
                ChordEvent(
                    start=round(st, 4),
                    end=round(en, 4),
                    measure=m_num,
                    beat=round(beat_in_m, 2),
                    chord=lbl,
                    shape=shape,
                    confidence=round(conf, 3),
                    diagram=get_chord_diagram(shape),
                )
            )

    return bpm, measures, raw_chords


def recommend_capos(chords: List[ChordEvent], max_capo: int = 7) -> List[CapoRecommendation]:
    """Evaluate Capo 0..max_capo and rank by playability (open chord ratio & low difficulty)."""
    sounding = [c.chord for c in chords if c.chord and c.chord != "N"]
    if not sounding:
        return [
            CapoRecommendation(capo=0, score=1.0, open_chord_ratio=1.0, unique_shapes=[])
        ]

    recs: List[CapoRecommendation] = []
    for capo in range(0, max_capo + 1):
        shapes = [transpose_chord_name(c, -capo) for c in sounding]
        diffs = [_chord_difficulty(s) for s in shapes]
        open_count = sum(1 for d in diffs if d <= 0.35)
        open_ratio = open_count / len(shapes)
        avg_diff = float(np.mean(diffs))
        # Slight penalty for very high capo positions so Capo 0 wins ties
        capo_penalty = capo * 0.012
        score = max(0.0, round(1.0 - avg_diff - capo_penalty, 3))

        seen = []
        for s in shapes:
            if s not in seen:
                seen.append(s)

        recs.append(
            CapoRecommendation(
                capo=capo,
                score=score,
                open_chord_ratio=round(open_ratio, 3),
                unique_shapes=seen[:8],
            )
        )

    recs.sort(key=lambda r: (r.score, r.open_chord_ratio, -r.capo), reverse=True)
    return recs


def apply_capo_to_chords(chords: List[ChordEvent], capo: int) -> List[ChordEvent]:
    """Return new ChordEvent list with updated capo-relative shapes and chord diagrams."""
    updated: List[ChordEvent] = []
    for c in chords:
        shape = transpose_chord_name(c.chord, -capo)
        updated.append(
            ChordEvent(
                start=c.start,
                end=c.end,
                measure=c.measure,
                beat=c.beat,
                chord=c.chord,
                shape=shape,
                confidence=c.confidence,
                diagram=get_chord_diagram(shape),
            )
        )
    return updated
