from __future__ import annotations

from itertools import product
from typing import Dict, List, Tuple

from .schemas import MeasureInfo, RawNote, TUNING_PRESETS, TabNote

MAX_FRET = 20
CHORD_WINDOW_SEC = 0.048  # Simultaneous note grouping window (48ms)


def get_tuning_midi(tuning_key: str) -> List[int]:
    preset = TUNING_PRESETS.get(tuning_key, TUNING_PRESETS["standard"])
    return list(preset["midi"])  # low string (6) -> high string (1)


def _filter_raw_notes(
    raw_notes: List[RawNote],
    tuning_midi: List[int],
    capo: int,
    min_duration_ms: int,
    confidence_threshold: float,
    simplify: bool,
) -> List[RawNote]:
    """Filter notes to playable guitar range, duration, confidence, and optional simplification."""
    min_pitch = min(tuning_midi) + capo
    max_pitch = max(tuning_midi) + capo + MAX_FRET
    min_dur = min_duration_ms / 1000.0

    filtered: List[RawNote] = []
    for n in raw_notes:
        dur = n.end - n.start
        if dur < min_dur:
            continue
        if n.confidence < confidence_threshold:
            continue
        if simplify and (dur < max(min_dur, 0.095) or n.velocity < 0.28):
            continue

        pitch = n.pitch
        # Octave fold gently if slightly outside range
        while pitch < min_pitch and pitch + 12 <= max_pitch:
            pitch += 12
        while pitch > max_pitch and pitch - 12 >= min_pitch:
            pitch -= 12

        if min_pitch <= pitch <= max_pitch:
            filtered.append(
                RawNote(
                    start=n.start,
                    end=n.end,
                    pitch=pitch,
                    velocity=n.velocity,
                    confidence=n.confidence,
                )
            )

    filtered.sort(key=lambda x: (x.start, -x.velocity, x.pitch))

    # Deduplicate overlapping identical pitches within 50ms
    deduped: List[RawNote] = []
    for n in filtered:
        if deduped and abs(n.start - deduped[-1].start) < 0.05 and n.pitch == deduped[-1].pitch:
            if n.velocity > deduped[-1].velocity:
                deduped[-1] = n
            continue
        deduped.append(n)
    return deduped


def _group_into_slices(notes: List[RawNote], simplify: bool) -> List[List[RawNote]]:
    """Group nearly simultaneous notes into playable chord/note slices."""
    if not notes:
        return []

    slices: List[List[RawNote]] = []
    current: List[RawNote] = [notes[0]]
    anchor = notes[0].start

    for n in notes[1:]:
        if n.start - anchor <= CHORD_WINDOW_SEC:
            current.append(n)
        else:
            slices.append(current)
            current = [n]
            anchor = n.start
    slices.append(current)

    max_poly = 3 if simplify else 6
    cleaned: List[List[RawNote]] = []
    for sl in slices:
        # Remove duplicate pitches inside same slice
        by_pitch: Dict[int, RawNote] = {}
        for n in sl:
            if n.pitch not in by_pitch or n.velocity > by_pitch[n.pitch].velocity:
                by_pitch[n.pitch] = n
        unique = list(by_pitch.values())
        if len(unique) > max_poly:
            # Always keep lowest bass + highest melody + strongest inner voices
            unique.sort(key=lambda x: x.pitch)
            keep = [unique[0], unique[-1]]
            middle = sorted(unique[1:-1], key=lambda x: x.velocity, reverse=True)
            keep.extend(middle[: max_poly - 2])
            unique = keep
        unique.sort(key=lambda x: x.pitch)
        cleaned.append(unique)

    return cleaned


def _candidate_positions_for_pitch(
    pitch: int,
    open_pitches: List[int],
) -> List[Tuple[int, int]]:
    """Return list of (string_num 1..6, fret 0..MAX_FRET) for a MIDI pitch.

    open_pitches is ordered low string (6) -> high string (1).
    """
    candidates: List[Tuple[int, int]] = []
    for idx, open_midi in enumerate(open_pitches):
        string_num = 6 - idx  # idx 0 -> string 6 (low E), idx 5 -> string 1 (high e)
        fret = pitch - open_midi
        if 0 <= fret <= MAX_FRET:
            candidates.append((string_num, fret))
    return candidates


def _enumerate_slice_fingerings(
    slice_notes: List[RawNote],
    open_pitches: List[int],
    max_states: int = 24,
) -> List[Tuple[Tuple[int, int], ...]]:
    """Generate valid string/fret assignments for a slice of simultaneous notes."""
    per_note_cands: List[List[Tuple[int, int]]] = []
    for n in slice_notes:
        cands = _candidate_positions_for_pitch(n.pitch, open_pitches)
        if not cands:
            # Fallback shouldn't occur after range filter, skip gracefully
            cands = [(1, 0)]
        per_note_cands.append(cands)

    valid: List[Tuple[float, Tuple[int, int], ...]] = []
    for combo in product(*per_note_cands):
        strings = [s for s, _ in combo]
        if len(set(strings)) != len(strings):
            continue  # Two notes cannot occupy the same string simultaneously

        fretted = [f for _, f in combo if f > 0]
        span = (max(fretted) - min(fretted)) if fretted else 0
        if span > 5:
            continue  # Unplayable stretch

        # Static cost of this chord shape
        avg_fret = (sum(fretted) / len(fretted)) if fretted else 0.0
        open_bonus = -0.35 * sum(1 for _, f in combo if f == 0)
        # Prefer natural ordering: lower pitch on thicker (higher-numbered) strings
        order_penalty = 0.0
        for i in range(len(combo) - 1):
            if combo[i][0] < combo[i + 1][0]:
                order_penalty += 2.5
        static_cost = span * 1.45 + avg_fret * 0.35 + open_bonus + order_penalty
        valid.append((static_cost, combo))

    if not valid:
        # Relax stretch constraint if a dense chord had no <=5 fret voicing
        for combo in product(*per_note_cands):
            strings = [s for s, _ in combo]
            if len(set(strings)) != len(strings):
                continue
            fretted = [f for _, f in combo if f > 0]
            span = (max(fretted) - min(fretted)) if fretted else 0
            avg_fret = (sum(fretted) / len(fretted)) if fretted else 0.0
            valid.append((span * 2.0 + avg_fret * 0.4, combo))

    if not valid:
        # Last resort: assign greedily on distinct strings
        used = set()
        fallback = []
        for cands in per_note_cands:
            chosen = next((c for c in cands if c[0] not in used), cands[0])
            used.add(chosen[0])
            fallback.append(chosen)
        return [tuple(fallback)]

    valid.sort(key=lambda x: x[0])
    return [combo for _, combo in valid[:max_states]]


def _anchor_fret(combo: Tuple[Tuple[int, int], ...]) -> float:
    fretted = [f for _, f in combo if f > 0]
    if not fretted:
        return 1.0  # Open position centers hand around fret 1-2
    return sum(fretted) / len(fretted)


def _static_cost(combo: Tuple[Tuple[int, int], ...]) -> float:
    fretted = [f for _, f in combo if f > 0]
    span = (max(fretted) - min(fretted)) if fretted else 0
    avg_fret = (sum(fretted) / len(fretted)) if fretted else 0.0
    open_bonus = -0.3 * sum(1 for _, f in combo if f == 0)
    high_neck_penalty = max(0.0, avg_fret - 12.0) * 0.6
    return span * 1.4 + avg_fret * 0.28 + open_bonus + high_neck_penalty


def _transition_cost(
    prev_combo: Tuple[Tuple[int, int], ...],
    curr_combo: Tuple[Tuple[int, int], ...],
    dt: float,
) -> float:
    """Cost of moving fretting hand from prev_combo to curr_combo over time dt."""
    prev_pos = _anchor_fret(prev_combo)
    curr_pos = _anchor_fret(curr_combo)
    fret_jump = abs(curr_pos - prev_pos)

    # Faster passages penalize large hand jumps more heavily
    speed_weight = 1.6 if dt < 0.25 else (1.1 if dt < 0.6 else 0.65)
    cost = fret_jump * speed_weight

    # Small string-crossing smoothness for single-note melodies
    if len(prev_combo) == 1 and len(curr_combo) == 1:
        string_jump = abs(curr_combo[0][0] - prev_combo[0][0])
        if string_jump > 1:
            cost += (string_jump - 1) * 0.35

    return cost


def _locate_in_measures(
    t: float,
    measures: List[MeasureInfo],
) -> Tuple[int, float, int]:
    """Map timestamp `t` to (measure_number, beat_in_measure, 16th_grid_step)."""
    for m in measures:
        if m.start <= t < m.end or m is measures[-1]:
            m_dur = max(0.1, m.end - m.start)
            frac = max(0.0, min(0.999, (t - m.start) / m_dur))
            beat = frac * m.beats
            total_steps = m.beats * 4  # 16th-note resolution
            grid_step = min(total_steps - 1, int(round(frac * total_steps)))
            return m.number, round(beat, 3), grid_step
    return 1, 0.0, 0


def solve_guitar_tab(
    raw_notes: List[RawNote],
    measures: List[MeasureInfo],
    bpm: float,
    tuning: str = "standard",
    capo: int = 0,
    min_duration_ms: int = 60,
    confidence_threshold: float = 0.32,
    simplify: bool = False,
) -> List[TabNote]:
    """Run Viterbi DP to assign optimal playable (string, fret) fingerings to raw notes."""
    tuning_midi = get_tuning_midi(tuning)
    open_pitches = [m + capo for m in tuning_midi]

    filtered = _filter_raw_notes(
        raw_notes=raw_notes,
        tuning_midi=tuning_midi,
        capo=capo,
        min_duration_ms=min_duration_ms,
        confidence_threshold=confidence_threshold,
        simplify=simplify,
    )
    if not filtered:
        return []

    slices = _group_into_slices(filtered, simplify=simplify)
    all_states = [_enumerate_slice_fingerings(sl, open_pitches) for sl in slices]

    # Viterbi DP
    n_slices = len(slices)
    dp: List[List[float]] = []
    backptr: List[List[int]] = []

    first_costs = [_static_cost(st) for st in all_states[0]]
    dp.append(first_costs)
    backptr.append([-1] * len(all_states[0]))

    for i in range(1, n_slices):
        dt = max(0.01, slices[i][0].start - slices[i - 1][0].start)
        prev_states = all_states[i - 1]
        curr_states = all_states[i]
        prev_dp = dp[i - 1]

        curr_dp: List[float] = []
        curr_bp: List[int] = []
        for curr_st in curr_states:
            sc = _static_cost(curr_st)
            best_cost = float("inf")
            best_j = 0
            for j, prev_st in enumerate(prev_states):
                total = prev_dp[j] + _transition_cost(prev_st, curr_st, dt) + sc
                if total < best_cost:
                    best_cost = total
                    best_j = j
            curr_dp.append(best_cost)
            curr_bp.append(best_j)
        dp.append(curr_dp)
        backptr.append(curr_bp)

    # Backtrack best path
    chosen_indices = [0] * n_slices
    last_dp = dp[-1]
    chosen_indices[-1] = min(range(len(last_dp)), key=lambda k: last_dp[k])
    for i in range(n_slices - 2, -1, -1):
        chosen_indices[i] = backptr[i + 1][chosen_indices[i + 1]]

    # Build TabNote list
    beat_dur = 60.0 / max(40.0, bpm)
    tab_notes: List[TabNote] = []
    note_id = 1

    for sl, state_idx, states in zip(slices, chosen_indices, all_states):
        combo = states[state_idx]
        # Shared quantized grid anchor for notes in the same chord slice
        slice_start = sl[0].start
        m_num, beat, grid_step = _locate_in_measures(slice_start, measures)

        for raw_n, (string_num, fret) in zip(sl, combo):
            dur_beats = max(0.25, round(((raw_n.end - raw_n.start) / beat_dur) * 4) / 4.0)
            tab_notes.append(
                TabNote(
                    id=note_id,
                    start=round(raw_n.start, 4),
                    end=round(raw_n.end, 4),
                    pitch=raw_n.pitch,
                    velocity=round(raw_n.velocity, 3),
                    string=string_num,
                    fret=fret,
                    abs_fret=fret + capo,
                    measure=m_num,
                    beat=beat,
                    duration_beats=dur_beats,
                    grid_step=grid_step,
                )
            )
            note_id += 1

    tab_notes.sort(key=lambda x: (x.measure, x.grid_step, x.start, -x.string))
    return tab_notes
