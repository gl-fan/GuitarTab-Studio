from __future__ import annotations

import json
import logging
import shutil
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

from .audio_utils import extract_audio_to_wav, prepare_web_video
from .chord_detector import apply_capo_to_chords, detect_chords, recommend_capos
from .schemas import (
    ChordEvent,
    MeasureInfo,
    RawNote,
    RecalculateRequest,
    StemsInfo,
    TUNING_PRESETS,
    TaskStatus,
    TranscribeOptions,
    TranscriptionResult,
)
from .stem_separator import separate_guitar_stem
from .tab_solver import solve_guitar_tab
from .transcriber import transcribe_guitar_audio
from .url_downloader import download_media_from_url, validate_media_url

logger = logging.getLogger(__name__)


class TranscriptionManager:
    """Manages async GPU transcription jobs, disk persistence, and fast recalculation."""

    def __init__(self, workspace_dir: Path):
        self.workspace_dir = workspace_dir
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._tasks: Dict[str, TaskStatus] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="guitar-gpu")
        self._load_existing_tasks()

    def _task_dir(self, task_id: str) -> Path:
        return self.workspace_dir / task_id

    def _load_existing_tasks(self) -> None:
        for child in sorted(self.workspace_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not child.is_dir():
                continue
            result_file = child / "result.json"
            if result_file.exists():
                try:
                    data = json.loads(result_file.read_text(encoding="utf-8"))
                    res = TranscriptionResult.model_validate(data)
                    self._tasks[res.task_id] = TaskStatus(
                        task_id=res.task_id,
                        status="completed",
                        stage="done",
                        progress=100,
                        message="扒谱已完成",
                        filename=res.filename,
                        result=res,
                    )
                except Exception as exc:
                    logger.warning("Failed to reload task %s: %s", child.name, exc)

    def list_tasks(self) -> List[TaskStatus]:
        with self._lock:
            return list(self._tasks.values())

    def get_task(self, task_id: str) -> Optional[TaskStatus]:
        with self._lock:
            return self._tasks.get(task_id)

    def delete_task(self, task_id: str) -> bool:
        with self._lock:
            existed = task_id in self._tasks
            self._tasks.pop(task_id, None)
        tdir = self._task_dir(task_id)
        if tdir.exists():
            shutil.rmtree(tdir, ignore_errors=True)
            existed = True
        return existed

    def submit_task(
        self,
        uploaded_file: Path,
        original_filename: str,
        options: TranscribeOptions,
    ) -> TaskStatus:
        task_id = uuid.uuid4().hex[:12]
        tdir = self._task_dir(task_id)
        tdir.mkdir(parents=True, exist_ok=True)

        dest_input = tdir / f"input{uploaded_file.suffix.lower() or '.bin'}"
        shutil.move(str(uploaded_file), str(dest_input))

        status = TaskStatus(
            task_id=task_id,
            status="queued",
            stage="queued",
            progress=2,
            message="任务已加入队列，准备开始处理...",
            filename=original_filename,
        )
        with self._lock:
            self._tasks[task_id] = status

        self._executor.submit(
            self._run_pipeline, task_id, dest_input, original_filename, options
        )
        return status

    def submit_url_task(
        self,
        url: str,
        options: TranscribeOptions,
        download_video: bool = True,
    ) -> TaskStatus:
        url = validate_media_url(url)
        task_id = uuid.uuid4().hex[:12]
        tdir = self._task_dir(task_id)
        tdir.mkdir(parents=True, exist_ok=True)

        status = TaskStatus(
            task_id=task_id,
            status="queued",
            stage="download",
            progress=2,
            message="正在准备下载在线音视频链接...",
            filename=url,
        )
        with self._lock:
            self._tasks[task_id] = status

        self._executor.submit(
            self._run_url_pipeline, task_id, url, options, download_video
        )
        return status

    def _run_url_pipeline(
        self,
        task_id: str,
        url: str,
        options: TranscribeOptions,
        download_video: bool,
    ) -> None:
        tdir = self._task_dir(task_id)
        try:
            self._update(
                task_id,
                status="processing",
                stage="download",
                progress=3,
                message="正在解析并下载在线链接...",
            )
            downloaded_path, display_name = download_media_from_url(
                url=url,
                output_dir=tdir,
                download_video=download_video,
                progress_cb=lambda p, msg: self._update(
                    task_id, stage="download", progress=p, message=msg
                ),
            )
            with self._lock:
                if task_id in self._tasks:
                    self._tasks[task_id].filename = display_name

            self._run_pipeline(task_id, downloaded_path, display_name, options)
        except Exception as exc:
            logger.error("URL task %s failed:\n%s", task_id, traceback.format_exc())
            self._update(
                task_id,
                status="failed",
                stage="error",
                progress=100,
                message="在线链接下载失败",
                error=str(exc),
            )

    def _update(
        self,
        task_id: str,
        *,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        progress: Optional[int] = None,
        message: Optional[str] = None,
        error: Optional[str] = None,
        result: Optional[TranscriptionResult] = None,
    ) -> None:
        with self._lock:
            cur = self._tasks.get(task_id)
            if not cur:
                return
            if status is not None:
                cur.status = status  # type: ignore[assignment]
            if stage is not None:
                cur.stage = stage
            if progress is not None:
                cur.progress = progress
            if message is not None:
                cur.message = message
            if error is not None:
                cur.error = error
            if result is not None:
                cur.result = result

    def _run_pipeline(
        self,
        task_id: str,
        input_path: Path,
        original_filename: str,
        options: TranscribeOptions,
    ) -> None:
        tdir = self._task_dir(task_id)
        try:
            # Stage 1: Media ingestion & FFmpeg extraction
            self._update(
                task_id,
                status="processing",
                stage="extract",
                progress=8,
                message="正在使用 FFmpeg 解析音视频并提取标准音频...",
            )
            original_wav = tdir / "original.wav"
            duration = extract_audio_to_wav(input_path, original_wav, sample_rate=44100)

            video_mp4 = prepare_web_video(input_path, tdir / "video.mp4")
            is_video = video_mp4 is not None

            # Stage 2: Optional Demucs 6-stem guitar separation
            if options.mode == "full_mix":
                self._update(
                    task_id,
                    stage="separate",
                    progress=18,
                    message="准备分离吉他音轨...",
                )
                guitar_wav, backing_wav = separate_guitar_stem(
                    input_wav=original_wav,
                    output_dir=tdir,
                    progress_cb=lambda p, msg: self._update(
                        task_id, stage="separate", progress=p, message=msg
                    ),
                )
                analysis_wav = guitar_wav
            else:
                guitar_wav = original_wav
                backing_wav = None
                analysis_wav = original_wav
                self._update(
                    task_id,
                    stage="separate",
                    progress=50,
                    message="纯吉他模式：已跳过分轨，直接进入分析...",
                )

            # Stage 3: Tempo, Beat Grid & Chord Recognition
            self._update(
                task_id,
                stage="chords",
                progress=58,
                message="正在检测 BPM、节拍小节与吉他和弦进行...",
            )
            # Detect chords on full mix for harmonic fullness in full_mix mode,
            # or on guitar stem if guitar_only. Actually guitar stem + original harmonic blend
            # works great; using original_wav in full_mix catches bass root notes clearly!
            chord_source_wav = original_wav if options.mode == "full_mix" else guitar_wav
            bpm, measures, base_chords = detect_chords(
                wav_path=chord_source_wav,
                duration=duration,
                time_signature=options.time_signature,
                capo=0,
            )
            recs = recommend_capos(base_chords, max_capo=7)
            chosen_capo = recs[0].capo if options.capo < 0 else options.capo
            chords = apply_capo_to_chords(base_chords, chosen_capo)

            # Stage 4: Polyphonic Guitar Note Transcription (Basic Pitch)
            raw_notes = transcribe_guitar_audio(
                wav_path=analysis_wav,
                progress_cb=lambda p, msg: self._update(
                    task_id, stage="transcribe", progress=p, message=msg
                ),
            )

            # Persist raw intermediate data for instant UI recalculation
            (tdir / "raw_notes.json").write_text(
                json.dumps([n.model_dump() for n in raw_notes], ensure_ascii=False),
                encoding="utf-8",
            )
            (tdir / "base_chords.json").write_text(
                json.dumps([c.model_dump() for c in base_chords], ensure_ascii=False),
                encoding="utf-8",
            )
            (tdir / "measures.json").write_text(
                json.dumps([m.model_dump() for m in measures], ensure_ascii=False),
                encoding="utf-8",
            )

            # Stage 5: Viterbi DP Guitar Fingering Solver
            self._update(
                task_id,
                stage="tab_solve",
                progress=92,
                message="正在通过动态规划优化吉他弦与品位指法...",
            )
            tab_notes = solve_guitar_tab(
                raw_notes=raw_notes,
                measures=measures,
                bpm=bpm,
                tuning=options.tuning,
                capo=chosen_capo,
                min_duration_ms=options.min_note_duration_ms,
                confidence_threshold=options.confidence_threshold,
                simplify=options.simplify,
            )

            tuning_info = TUNING_PRESETS.get(options.tuning, TUNING_PRESETS["standard"])
            beats_per_measure = {"4/4": 4, "3/4": 3, "6/8": 6}.get(options.time_signature, 4)

            stems = StemsInfo(
                original=f"/api/tasks/{task_id}/media/original",
                guitar=f"/api/tasks/{task_id}/media/guitar",
                backing=(
                    f"/api/tasks/{task_id}/media/backing"
                    if backing_wav and backing_wav.exists()
                    else None
                ),
                video=(
                    f"/api/tasks/{task_id}/media/video"
                    if video_mp4 and video_mp4.exists()
                    else None
                ),
            )

            final_options = options.model_copy(update={"capo": chosen_capo})
            result = TranscriptionResult(
                task_id=task_id,
                filename=original_filename,
                is_video=is_video,
                mode=options.mode,
                duration=round(duration, 3),
                bpm=bpm,
                time_signature=options.time_signature,
                beats_per_measure=beats_per_measure,
                tuning=options.tuning,
                tuning_name=str(tuning_info["name"]),
                tuning_labels=list(tuning_info["labels"]),  # type: ignore[arg-type]
                tuning_midi=list(tuning_info["midi"]),  # type: ignore[arg-type]
                capo=chosen_capo,
                recommended_capos=recs[:4],
                measures=measures,
                chords=chords,
                notes=tab_notes,
                raw_note_count=len(raw_notes),
                stems=stems,
                options=final_options,
            )

            (tdir / "result.json").write_text(
                result.model_dump_json(indent=2), encoding="utf-8"
            )

            self._update(
                task_id,
                status="completed",
                stage="done",
                progress=100,
                message=f"扒谱完成！共识别 {len(tab_notes)} 个六线谱音符与 {len(chords)} 个和弦段落。",
                result=result,
            )
        except Exception as exc:
            logger.error("Task %s failed:\n%s", task_id, traceback.format_exc())
            self._update(
                task_id,
                status="failed",
                stage="error",
                progress=100,
                message="扒谱处理失败",
                error=str(exc),
            )

    def recalculate_task(
        self, task_id: str, req: RecalculateRequest
    ) -> TranscriptionResult:
        """Instantly recompute guitar tab fingerings & capo chord shapes without re-running AI."""
        task = self.get_task(task_id)
        if not task or not task.result:
            raise KeyError("任务不存在或尚未完成")

        tdir = self._task_dir(task_id)
        raw_notes = [
            RawNote.model_validate(item)
            for item in json.loads((tdir / "raw_notes.json").read_text(encoding="utf-8"))
        ]
        base_chords = [
            ChordEvent.model_validate(item)
            for item in json.loads((tdir / "base_chords.json").read_text(encoding="utf-8"))
        ]

        prev = task.result
        # Re-detect measures if time signature changed
        if req.time_signature != prev.time_signature:
            chord_src = tdir / ("original.wav" if prev.mode == "full_mix" else "guitar.wav")
            if not chord_src.exists():
                chord_src = tdir / "original.wav"
            bpm, measures, base_chords = detect_chords(
                wav_path=chord_src,
                duration=prev.duration,
                time_signature=req.time_signature,
                capo=0,
            )
            (tdir / "base_chords.json").write_text(
                json.dumps([c.model_dump() for c in base_chords], ensure_ascii=False),
                encoding="utf-8",
            )
            (tdir / "measures.json").write_text(
                json.dumps([m.model_dump() for m in measures], ensure_ascii=False),
                encoding="utf-8",
            )
        else:
            bpm = prev.bpm
            measures = [
                MeasureInfo.model_validate(item)
                for item in json.loads((tdir / "measures.json").read_text(encoding="utf-8"))
            ]

        chords = apply_capo_to_chords(base_chords, req.capo)
        tab_notes = solve_guitar_tab(
            raw_notes=raw_notes,
            measures=measures,
            bpm=bpm,
            tuning=req.tuning,
            capo=req.capo,
            min_duration_ms=req.min_note_duration_ms,
            confidence_threshold=req.confidence_threshold,
            simplify=req.simplify,
        )

        tuning_info = TUNING_PRESETS.get(req.tuning, TUNING_PRESETS["standard"])
        beats_per_measure = {"4/4": 4, "3/4": 3, "6/8": 6}.get(req.time_signature, 4)

        updated = prev.model_copy(
            update={
                "bpm": bpm,
                "time_signature": req.time_signature,
                "beats_per_measure": beats_per_measure,
                "tuning": req.tuning,
                "tuning_name": str(tuning_info["name"]),
                "tuning_labels": list(tuning_info["labels"]),
                "tuning_midi": list(tuning_info["midi"]),
                "capo": req.capo,
                "measures": measures,
                "chords": chords,
                "notes": tab_notes,
                "options": prev.options.model_copy(
                    update={
                        "tuning": req.tuning,
                        "capo": req.capo,
                        "time_signature": req.time_signature,
                        "min_note_duration_ms": req.min_note_duration_ms,
                        "confidence_threshold": req.confidence_threshold,
                        "simplify": req.simplify,
                    }
                ),
            }
        )

        (tdir / "result.json").write_text(updated.model_dump_json(indent=2), encoding="utf-8")
        self._update(task_id, result=updated)
        return updated

    def get_media_file(self, task_id: str, stem: str) -> Optional[Path]:
        tdir = self._task_dir(task_id)
        mapping = {
            "original": tdir / "original.wav",
            "guitar": tdir / "guitar.wav",
            "backing": tdir / "backing.wav",
            "video": tdir / "video.mp4",
        }
        path = mapping.get(stem)
        if stem == "guitar" and path and not path.exists():
            # In guitar_only mode, original.wav IS the guitar track
            path = tdir / "original.wav"
        if path and path.exists():
            return path
        return None
