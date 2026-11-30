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
        cur.execute("SELECT audio_url FROM product_closeread WHERE task_id=%s", (task_id,))
        (audio_url,) = cur.fetchone()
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
        if script:
            from faster_whisper.audio import decode_audio

            timeline, _ = repair_up_to_three_rounds(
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
        cur.execute("SELECT id FROM product_closeread WHERE task_id=%s FOR UPDATE", (task_id,))
        cur.fetchone()
        db.save_word_timestamps(task_id, database_segments)
        cur.execute("""DELETE w FROM whisper_aligned_word w JOIN whisper_run r ON r.id=w.run_id
                       WHERE r.task_id=%s AND r.sub_stage='closeread_transcription'""", (task_id,))
        cur.execute("""DELETE FROM whisper_run WHERE task_id=%s
                       AND sub_stage='closeread_transcription'""", (task_id,))
        cur.execute("""INSERT INTO whisper_run
            (task_id,sub_stage,language,input_audio_url,input_duration_ms,engine,model,model_path,status,finished_at)
            VALUES (%s,'closeread_transcription',%s,%s,%s,'faster-whisper',%s,%s,'success',NOW())""",
            (task_id, info.language or "und", audio_url, round(duration * 1000),
             whisper_asr.WHISPER_MODEL, whisper_asr._model_name_or_path()))
        run_id = cur.lastrowid
        rows = []
        for word in timeline:
            start, end = round(word["start"] * 1000), round(word["end"] * 1000)
            rows.append((run_id, task_id, word["word_id"], word["text"], start, end, end - start))
        cur.executemany("""INSERT INTO whisper_aligned_word
            (run_id,task_id,global_word_index,text,start_time,end_time,duration_ms)
            VALUES (%s,%s,%s,%s,%s,%s,%s)""", rows)
        cur.execute("UPDATE product_closeread SET audio_duration=%s WHERE task_id=%s", (duration, task_id))
        conn.commit()
    return {}
