from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# MIDI pitches from low string (string 6) to high string (string 1)
TUNING_PRESETS: Dict[str, Dict[str, object]] = {
    "standard": {
        "name": "标准调弦 (E A D G B E)",
        "labels": ["E", "A", "D", "G", "B", "e"],
        "midi": [40, 45, 50, 55, 59, 64],
    },
    "drop_d": {
        "name": "Drop D (D A D G B E)",
        "labels": ["D", "A", "D", "G", "B", "e"],
        "midi": [38, 45, 50, 55, 59, 64],
    },
    "half_step_down": {
        "name": "降半音 (Eb Ab Db Gb Bb Eb)",
        "labels": ["Eb", "Ab", "Db", "Gb", "Bb", "eb"],
        "midi": [39, 44, 49, 54, 58, 63],
    },
    "dadgad": {
        "name": "DADGAD (指弹常用)",
        "labels": ["D", "A", "D", "G", "A", "d"],
        "midi": [38, 45, 50, 55, 57, 62],
    },
    "open_g": {
        "name": "Open G (D G D G B D)",
        "labels": ["D", "G", "D", "G", "B", "d"],
        "midi": [38, 43, 50, 55, 59, 62],
    },
}


class RawNote(BaseModel):
    start: float
    end: float
    pitch: int
    velocity: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TabNote(BaseModel):
    id: int
    start: float
    end: float
    pitch: int
    velocity: float
    string: int = Field(ge=1, le=6, description="1=最细高音弦, 6=最粗低音弦")
    fret: int = Field(ge=0, le=24, description="相对变调夹的品位，0为空弦")
    abs_fret: int = Field(ge=0, le=24, description="指板绝对品位")
    measure: int = Field(ge=1)
    beat: float = Field(ge=0.0)
    duration_beats: float = Field(gt=0.0)
    grid_step: int = Field(ge=0, description="小节内16分音符步进位置")


class ChordDiagram(BaseModel):
    name: str
    frets: List[int]  # 6 strings from low (6) to high (1); -1 means muted
    base_fret: int = 1


class ChordEvent(BaseModel):
    start: float
    end: float
    measure: int
    beat: float
    chord: str  # Sounding chord name, e.g., "F#m"
    shape: str  # Capo-relative chord shape, e.g., "Em"
    confidence: float
    diagram: Optional[ChordDiagram] = None


class CapoRecommendation(BaseModel):
    capo: int
    score: float
    open_chord_ratio: float
    unique_shapes: List[str]


class MeasureInfo(BaseModel):
    number: int
    start: float
    end: float
    beats: int


class StemsInfo(BaseModel):
    original: Optional[str] = None
    guitar: Optional[str] = None
    backing: Optional[str] = None
    video: Optional[str] = None


class TranscribeOptions(BaseModel):
    mode: Literal["full_mix", "guitar_only"] = "full_mix"
    tuning: str = "standard"
    capo: int = Field(default=-1, ge=-1, le=7, description="-1 表示自动推荐最佳变调夹")
    time_signature: Literal["4/4", "3/4", "6/8"] = "4/4"
    min_note_duration_ms: int = Field(default=60, ge=20, le=400)
    confidence_threshold: float = Field(default=0.32, ge=0.05, le=0.95)
    simplify: bool = False


class RecalculateRequest(BaseModel):
    tuning: str = "standard"
    capo: int = Field(default=0, ge=0, le=7)
    time_signature: Literal["4/4", "3/4", "6/8"] = "4/4"
    min_note_duration_ms: int = Field(default=60, ge=20, le=400)
    confidence_threshold: float = Field(default=0.32, ge=0.05, le=0.95)
    simplify: bool = False


class TranscribeUrlRequest(BaseModel):
    url: str
    mode: Literal["full_mix", "guitar_only"] = "full_mix"
    tuning: str = "standard"
    capo: int = Field(default=-1, ge=-1, le=7)
    time_signature: Literal["4/4", "3/4", "6/8"] = "4/4"
    min_note_duration_ms: int = Field(default=60, ge=20, le=400)
    confidence_threshold: float = Field(default=0.32, ge=0.05, le=0.95)
    simplify: bool = False
    download_video: bool = True


class TranscriptionResult(BaseModel):
    task_id: str
    filename: str
    is_video: bool = False
    mode: Literal["full_mix", "guitar_only"] = "full_mix"
    duration: float
    bpm: float
    time_signature: str
    beats_per_measure: int
    tuning: str
    tuning_name: str
    tuning_labels: List[str]
    tuning_midi: List[int]
    capo: int
    recommended_capos: List[CapoRecommendation]
    measures: List[MeasureInfo]
    chords: List[ChordEvent]
    notes: List[TabNote]
    raw_note_count: int
    stems: StemsInfo
    options: TranscribeOptions


class TaskStatus(BaseModel):
    task_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    stage: str
    progress: int = Field(ge=0, le=100)
    message: str
    filename: str
    error: Optional[str] = None
    result: Optional[TranscriptionResult] = None
