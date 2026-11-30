"""Transcribe mixed-language CloseRead speech with native word timestamps."""

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from . import db, storage, whisper_asr
from .closeread_repair import repair_up_to_three_rounds


@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel

    device = whisper_asr._runtime_device_for_engine()
    return WhisperModel(whisper_asr._model_name_or_path(), device=device, num_workers=2,
                        compute_type="int8" if device == "cpu" else "float16",
                        download_root=whisper_asr.WHISPER_DOWNLOAD_ROOT)


@lru_cache(maxsize=1)
def _aligner():
    from stable_whisper import load_faster_whisper

    device = whisper_asr._runtime_device_for_engine()
    return load_faster_whisper(whisper_asr._model_name_or_path(), device=device,
                               compute_type="int8" if device == "cpu" else "float16",
                               download_root=whisper_asr.WHISPER_DOWNLOAD_ROOT)


def transcribe(task_id):
    with db.connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT audio_url, generation FROM product_closeread WHERE task_id=%s", (task_id,))
        audio_url, generation = cur.fetchone()
        cur.execute("""SELECT body FROM product_closeread_script_part
                       WHERE task_id=%s ORDER BY paragraph_index,`index`""", (task_id,))
        script = "\n".join(body for (body,) in cur.fetchall())
    with TemporaryDirectory() as work:
        directory = Path(work)
        audio = storage.download(audio_url, directory / "speech")
        segments, info = _model().transcribe(str(audio), word_timestamps=True, multilingual=True,
                                            condition_on_previous_text=False)
        duration = float(info.duration)
        timeline = []
        database_segments = []
        for segment in segments:
            words = []
            for word in segment.words or []:
                start, end = max(0.0, word.start), min(duration, word.end)
                if not word.word.strip() or start >= end:
                    continue
                text = word.word.strip()
                words.append({"word": text, "start": start, "end": end})
                timeline.append({"word_id": len(timeline) + 1, "text": text, "start": start, "end": end})
            database_segments.append({"words": words})
        if not timeline:
            raise ValueError("CloseRead audio has no recognized words")
        diagnostics = []
        if script:
            from faster_whisper.audio import decode_audio

            timeline, diagnostics = repair_up_to_three_rounds(
                timeline, script, duration, decode_audio(str(audio)), _model(), _aligner,
            )
            for index, word in enumerate(timeline, 1):
                word["word_id"] = index
            recovered = [{"words": [{"word": word["text"], "start": word["start"], "end": word["end"]}]}
                         for word in timeline if "timing_source" in word]
            database_segments.extend(recovered)
            database_segments.sort(key=lambda segment: segment["words"][0]["start"]
                                   if segment["words"] else duration)
    with db.connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT generation FROM product_closeread WHERE task_id=%s FOR UPDATE", (task_id,))
        if cur.fetchone() != (generation,):
            return {}
        db.save_word_timestamps(task_id, database_segments)
        for table in ("asr_word", "asr_gap_repair"):
            cur.execute(f"DELETE FROM product_closeread_{table} WHERE task_id=%s AND generation=%s",
                        (task_id, generation))
        cur.executemany("""INSERT INTO product_closeread_asr_word
            (task_id,generation,position,word_text,start_time,end_time,timing_source)
            VALUES (%s,%s,%s,%s,%s,%s,%s)""",
            [(task_id, generation, word["word_id"], word["text"], word["start"], word["end"],
              word.get("timing_source")) for word in timeline])
        if diagnostics:
            cur.executemany("""INSERT INTO product_closeread_asr_gap_repair
                (task_id,generation,position,round_number,start_time,end_time,recovered,remaining_characters,status)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                [(task_id, generation, index, report["round"], report["start"], report["end"],
                  report["recovered"], report.get("remaining_characters"), report["status"])
                 for index, report in enumerate(diagnostics, 1)])
        cur.execute("UPDATE product_closeread SET audio_duration=%s WHERE task_id=%s", (duration, task_id))
        conn.commit()
    return {}
