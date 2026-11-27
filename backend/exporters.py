from __future__ import annotations

import io
from collections import defaultdict
from typing import Dict, List, Tuple
from xml.etree import ElementTree as ET

import pretty_midi

from .chord_detector import parse_chord_name
from .schemas import TranscriptionResult

STEP_MAP = [
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("E", -1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("A", -1),
    ("A", 0),
    ("B", -1),
    ("B", 0),
]

KIND_MAP = {
    "": "major",
    "m": "minor",
    "7": "dominant",
    "maj7": "major-seventh",
    "m7": "minor-seventh",
    "sus4": "suspended-fourth",
    "sus2": "suspended-second",
}


def _midi_to_step_alter_octave(midi: int) -> Tuple[str, int, int]:
    step, alter = STEP_MAP[midi % 12]
    octave = (midi // 12) - 1
    return step, alter, octave


def export_ascii_tab(result: TranscriptionResult, measures_per_line: int = 4) -> str:
    """Render classic 6-line monospace ASCII guitar tab with chord headers."""
    lines: List[str] = [
        f"====================================================================",
        f"  GuitarTab Studio - 自动扒谱六线谱",
        f"  曲目: {result.filename}",
        f"  速度: {result.bpm} BPM | 拍号: {result.time_signature} | 调弦: {result.tuning_name}",
        f"  变调夹 (Capo): {'不使用 (0品)' if result.capo == 0 else f'第 {result.capo} 品'}",
        f"====================================================================",
        "",
    ]

    # Map notes & chords by measure
    notes_by_measure: Dict[int, Dict[int, Dict[int, int]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for n in result.notes:
        notes_by_measure[n.measure][n.grid_step][n.string] = n.fret

    chords_by_measure: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    for c in result.chords:
        step = int(round(c.beat * 4))
        label = c.shape if result.capo > 0 else c.chord
        if result.capo > 0 and c.shape != c.chord:
            label = f"{c.shape}({c.chord})"
        chords_by_measure[c.measure].append((step, label))

    # Tuning labels from string 1 (top line) to string 6 (bottom line)
    str_labels = list(reversed(result.tuning_labels))
    steps_per_measure = result.beats_per_measure * 4  # 16 steps for 4/4
    cell_width = 2  # 2 chars per 16th-note step

    measures = result.measures
    for start_idx in range(0, len(measures), measures_per_line):
        chunk = measures[start_idx : start_idx + measures_per_line]
        chord_row = "    "
        string_rows = [f"{lbl:<2}|" for lbl in str_labels]
        measure_hdr = "    "

        for m in chunk:
            m_width = steps_per_measure * cell_width
            m_tag = f"M{m.number}"
            measure_hdr += m_tag.ljust(m_width + 1)

            # Build chord row for this measure
            c_chars = [" "] * m_width
            for step, lbl in chords_by_measure.get(m.number, []):
                pos = min(max(0, step * cell_width), max(0, m_width - len(lbl)))
                for k, ch in enumerate(lbl):
                    if pos + k < m_width:
                        c_chars[pos + k] = ch
            chord_row += "".join(c_chars) + " "

            # Build 6 string lines for this measure
            for s_idx in range(6):
                string_num = s_idx + 1  # 1 (top/high e) .. 6 (bottom/low E)
                seg = []
                for step in range(steps_per_measure):
                    fret = notes_by_measure.get(m.number, {}).get(step, {}).get(string_num)
                    if fret is None:
                        seg.append("--")
                    elif fret < 10:
                        seg.append(f"{fret}-")
                    else:
                        seg.append(f"{fret}")
                string_rows[s_idx] += "".join(seg) + "|"

        lines.append(measure_hdr.rstrip())
        if chord_row.strip():
            lines.append(chord_row.rstrip())
        lines.extend(string_rows)
        lines.append("")

    return "\n".join(lines)


def export_midi_bytes(result: TranscriptionResult) -> bytes:
    """Generate a standard MIDI file containing the transcribed guitar track."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=max(40.0, float(result.bpm)))

    # Program 25 = Acoustic Guitar (steel)
    guitar_inst = pretty_midi.Instrument(program=25, name="Guitar Tab")
    for n in result.notes:
        vel = int(max(30, min(127, round(n.velocity * 115 + 12))))
        end_t = max(n.start + 0.05, n.end)
        guitar_inst.notes.append(
            pretty_midi.Note(velocity=vel, pitch=int(n.pitch), start=float(n.start), end=float(end_t))
        )
    pm.instruments.append(guitar_inst)

    buf = io.BytesIO()
    pm.write(buf)
    return buf.getvalue()


def export_musicxml(result: TranscriptionResult) -> str:
    """Export MusicXML 4.0 with Guitar TAB staff, tuning, chord symbols, and string/fret tags.

    Compatible with Guitar Pro 7/8, TuxGuitar, and MuseScore.
    """
    score = ET.Element("score-partwise", version="4.0")

    work = ET.SubElement(score, "work")
    ET.SubElement(work, "work-title").text = result.filename

    ident = ET.SubElement(score, "identification")
    encoding = ET.SubElement(ident, "encoding")
    ET.SubElement(encoding, "software").text = "GuitarTab Studio"

    part_list = ET.SubElement(score, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(score_part, "part-name").text = "Guitar"
    midi_inst = ET.SubElement(score_part, "midi-instrument", id="P1-I1")
    ET.SubElement(midi_inst, "midi-channel").text = "1"
    ET.SubElement(midi_inst, "midi-program").text = "26"

    part = ET.SubElement(score, "part", id="P1")
    divisions = 4  # 4 divisions per quarter note -> 16th-note grid
    steps_per_measure = result.beats_per_measure * divisions
    beats_num, beat_type = result.time_signature.split("/")

    notes_by_measure: Dict[int, Dict[int, List]] = defaultdict(lambda: defaultdict(list))
    for n in result.notes:
        notes_by_measure[n.measure][n.grid_step].append(n)

    chords_by_measure: Dict[int, Dict[int, str]] = defaultdict(dict)
    for c in result.chords:
        step = min(steps_per_measure - 1, max(0, int(round(c.beat * divisions))))
        chords_by_measure[c.measure][step] = c.shape if result.capo > 0 else c.chord

    for idx, m in enumerate(result.measures):
        m_el = ET.SubElement(part, "measure", number=str(m.number))

        if idx == 0:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = str(divisions)
            key = ET.SubElement(attrs, "key")
            ET.SubElement(key, "fifths").text = "0"
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = beats_num
            ET.SubElement(time_el, "beat-type").text = beat_type
            clef = ET.SubElement(attrs, "clef")
            ET.SubElement(clef, "sign").text = "TAB"
            ET.SubElement(clef, "line").text = "5"

            staff_details = ET.SubElement(attrs, "staff-details")
            ET.SubElement(staff_details, "staff-lines").text = "6"
            # staff-tuning line="1" is lowest string (6th string) in MusicXML
            for line_num, open_midi in enumerate(result.tuning_midi, start=1):
                st = ET.SubElement(staff_details, "staff-tuning", line=str(line_num))
                step, alter, octave = _midi_to_step_alter_octave(open_midi)
                ET.SubElement(st, "tuning-step").text = step
                if alter != 0:
                    ET.SubElement(st, "tuning-alter").text = str(alter)
                ET.SubElement(st, "tuning-octave").text = str(octave)
            if result.capo > 0:
                ET.SubElement(staff_details, "capo").text = str(result.capo)

            direction = ET.SubElement(m_el, "direction", placement="above")
            dir_type = ET.SubElement(direction, "direction-type")
            metro = ET.SubElement(dir_type, "metronome")
            ET.SubElement(metro, "beat-unit").text = "quarter"
            ET.SubElement(metro, "per-minute").text = str(int(round(result.bpm)))
            ET.SubElement(direction, "sound", tempo=str(round(result.bpm, 1)))

        m_notes = notes_by_measure.get(m.number, {})
        m_chords = chords_by_measure.get(m.number, {})

        # Walk measure timeline step-by-step so durations strictly sum to steps_per_measure
        step = 0
        while step < steps_per_measure:
            if step in m_chords:
                root_pc, qual = parse_chord_name(m_chords[step])
                if root_pc is not None:
                    harm = ET.SubElement(m_el, "harmony")
                    r_step, r_alter, _ = _midi_to_step_alter_octave(60 + root_pc)
                    root_el = ET.SubElement(harm, "root")
                    ET.SubElement(root_el, "root-step").text = r_step
                    if r_alter != 0:
                        ET.SubElement(root_el, "root-alter").text = str(r_alter)
                    ET.SubElement(harm, "kind", text=qual).text = KIND_MAP.get(qual, "major")

            # Find distance to next occupied step or chord
            next_event = steps_per_measure
            for probe in range(step + 1, steps_per_measure):
                if probe in m_notes or probe in m_chords:
                    next_event = probe
                    break
            dur_steps = max(1, next_event - step)

            if step in m_notes:
                slice_notes = sorted(m_notes[step], key=lambda x: x.pitch)
                for n_idx, tab_n in enumerate(slice_notes):
                    note_el = ET.SubElement(m_el, "note")
                    if n_idx > 0:
                        ET.SubElement(note_el, "chord")
                    pitch_el = ET.SubElement(note_el, "pitch")
                    p_step, p_alter, p_oct = _midi_to_step_alter_octave(tab_n.pitch)
                    ET.SubElement(pitch_el, "step").text = p_step
                    if p_alter != 0:
                        ET.SubElement(pitch_el, "alter").text = str(p_alter)
                    ET.SubElement(pitch_el, "octave").text = str(p_oct)

                    ET.SubElement(note_el, "duration").text = str(dur_steps)
                    ET.SubElement(note_el, "voice").text = "1"
                    n_type, is_dotted = _steps_to_note_type(dur_steps)
                    ET.SubElement(note_el, "type").text = n_type
                    if is_dotted:
                        ET.SubElement(note_el, "dot")

                    notations = ET.SubElement(note_el, "notations")
                    tech = ET.SubElement(notations, "technical")
                    ET.SubElement(tech, "string").text = str(tab_n.string)
                    ET.SubElement(tech, "fret").text = str(tab_n.fret)
            else:
                rest_el = ET.SubElement(m_el, "note")
                ET.SubElement(rest_el, "rest")
                ET.SubElement(rest_el, "duration").text = str(dur_steps)
                ET.SubElement(rest_el, "voice").text = "1"
                r_type, is_dotted = _steps_to_note_type(dur_steps)
                ET.SubElement(rest_el, "type").text = r_type
                if is_dotted:
                    ET.SubElement(rest_el, "dot")

            step = next_event

    ET.indent(score, space="  ")
    xml_body = ET.tostring(score, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + xml_body


def _steps_to_note_type(steps: int) -> Tuple[str, bool]:
    """Return (musicxml_type, is_dotted) for a duration measured in 16th-note steps."""
    if steps >= 16:
        return "whole", False
    if steps >= 12:
        return "half", True
    if steps >= 8:
        return "half", False
    if steps >= 6:
        return "quarter", True
    if steps >= 4:
        return "quarter", False
    if steps >= 3:
        return "eighth", True
    if steps >= 2:
        return "eighth", False
    return "16th", False
