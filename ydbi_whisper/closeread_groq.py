"""CloseRead transcription using Groq and sample-accurate WAV windows."""

import json
import logging
import math
import sys
import time
import wave
from array import array
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from http.client import RemoteDisconnected
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from . import db, storage
from .closeread import save_transcription

log = logging.getLogger(__name__)
SUB_STAGE = "closeread_groq_transcription"
MODEL = "whisper-large-v3"
MAX_WAV_BYTES = 24_500_000
MAX_REPAIR_ROUNDS = 5
ENDPOINT = "https://api.groq.com/openai/v1/audio/transcriptions"


def _pause_ranges(audio):
    rate = audio.getframerate()
    hop = max(1, round(rate * 0.02))
    channels = audio.getnchannels()
    width = audio.getsampwidth()
    if width != 2 or audio.getcomptype() != "NONE":
        raise ValueError("CloseRead Groq requires uncompressed 16-bit PCM WAV")
    threshold_squared = (32768 * 10 ** (-45 / 20)) ** 2
    pauses = []
    first_quiet = None
    frame = 0
    while data := audio.readframes(hop * 500):
        samples = array("h")
        samples.frombytes(data)
        if sys.byteorder != "little":
            samples.byteswap()
        size = hop * channels
        for offset in range(0, len(samples), size):
            block = samples[offset:offset + size]
            power = sum(sample * sample for sample in block) / len(block)
            if power <= threshold_squared:
                if first_quiet is None:
                    first_quiet = frame
            elif first_quiet is not None:
                if frame - first_quiet >= round(rate * 0.1):
                    pauses.append((first_quiet, frame))
                first_quiet = None
            frame += hop
    if first_quiet is not None and audio.getnframes() - first_quiet >= rate * 0.1:
        pauses.append((first_quiet, audio.getnframes()))
    return pauses


def _split(start, end, max_frames, rate, pauses):
    count = math.ceil((end - start) / max_frames)
    left = start
    for index in range(1, count):
        target = start + (end - start) * index // count
        minimum = max(left + 1, end - (count - index) * max_frames)
        maximum = min(left + max_frames, end - (count - index))
        nearby = []
        for begin, finish in pauses:
            cut = (begin + finish) // 2
            if minimum <= cut <= maximum and abs(cut - target) <= 30 * rate:
                nearby.append((finish - begin, -abs(cut - target), cut))
        cut = max(nearby)[2] if nearby else min(max(target, minimum), maximum)
        if not nearby:
            log.warning("CloseRead Groq no pause near %.3fs; using sample boundary %.3fs",
                        target / rate, cut / rate)
        yield left, cut
        left = cut
    yield left, end


def _gaps(words, total, rate):
    edge = 0
    gaps = []
    for _, start, end in words:
        if start - edge >= 2 * rate:
            gaps.append((edge, start))
        edge = max(edge, end)
    if total - edge >= 2 * rate:
        gaps.append((edge, total))
    return gaps


def _repair_windows(gaps, total, pauses, rate):
    anchors = [(a + b) // 2 for a, b in pauses if b - a >= round(0.24 * rate)]
    windows = []
    for start, end in gaps:
        before = bisect_left(anchors, start) - 1
        after = bisect_right(anchors, end)
        left = anchors[before] if before >= 0 else 0
        right = anchors[after] if after < len(anchors) else total
        if windows and left <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(right, windows[-1][1]))
        else:
            windows.append((left, right))
    return windows


def _write_batches(audio, windows, directory, max_frames, *, separator=0):
    """Persist sample offsets with each request until its response is reconciled."""
    frame_bytes = audio.getsampwidth() * audio.getnchannels()
    batches = []
    writer = None
    try:
        for start, end in windows:
            length = end - start
            if writer is None or not separator or cursor + separator + length > max_frames:
                if writer is not None:
                    writer.close()
                path = directory / f"{len(batches):04d}.wav"
                spans = []
                batches.append((path, spans))
                writer = wave.open(str(path), "wb")
                writer.setparams(audio.getparams())
                cursor = 0
            if cursor:
                writer.writeframesraw(bytes(separator * frame_bytes))
                cursor += separator
            spans.append((cursor, cursor + length, start))
            audio.setpos(start)
            remaining = length
            while remaining:
                size = min(remaining, 65536)
                data = audio.readframes(size)
                if len(data) != size * frame_bytes:
                    raise ValueError("CloseRead source WAV is truncated")
                writer.writeframesraw(data)
                remaining -= size
            cursor += length
    finally:
        if writer is not None:
            writer.close()
    return batches


def _request_with_pool(path, keys):
    attempted = set()
    while len(attempted) < len(keys):
        with db.connect() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT name, COALESCE(cooldown_until <= UTC_TIMESTAMP(6), TRUE) "
                "FROM whisper_groq_account WHERE enabled=1 "
                "ORDER BY last_used_at, name FOR UPDATE"
            )
            rows = cur.fetchall()
            name = next((name for name, available in rows
                         if name in keys and name not in attempted and available), None)
            if name is None:
                break
            cur.execute("UPDATE whisper_groq_account SET last_used_at=UTC_TIMESTAMP(6) WHERE name=%s", (name,))
            conn.commit()
        attempted.add(name)
        try:
            return _request_with_transport_retry(path, keys[name])
        except HTTPError as exc:
            if exc.code != 429:
                raise RuntimeError(f"Groq transcription failed: HTTP {exc.code}") from exc
            retry_after = exc.headers.get("Retry-After", "")
            delay = max(1, int(retry_after)) if retry_after.isdecimal() else 60
            exc.close()
            with db.connect() as conn:
                cur = conn.cursor()
                cur.execute(
                    "UPDATE whisper_groq_account SET cooldown_until="
                    "GREATEST(COALESCE(cooldown_until, UTC_TIMESTAMP(6)), "
                    "TIMESTAMPADD(SECOND, %s, UTC_TIMESTAMP(6))) WHERE name=%s",
                    (delay, name),
                )
                conn.commit()
            log.warning("CloseRead Groq account=%s rate limited for %ss", name, delay)
    raise RuntimeError("CloseRead Groq has no available account; retry after cooldown")


def _keys():
    with db.connect() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT name, api_key FROM whisper_groq_account "
            "WHERE enabled=1 AND OCTET_LENGTH(api_key)>0"
        )
        keys = {name: key.decode("ascii") for name, key in cur.fetchall()}
    if not keys:
        raise RuntimeError("No enabled Groq credentials in whisper_groq_account")
    return keys


def _request_with_transport_retry(path, key):
    for attempt in range(1, 4):
        try:
            return _request(path, key)
        except HTTPError:
            raise
        except (URLError, RemoteDisconnected, ConnectionError, TimeoutError) as exc:
            cause = exc.reason if isinstance(exc, URLError) else exc
            if not isinstance(cause, (RemoteDisconnected, ConnectionError, TimeoutError)):
                raise
            if attempt == 3:
                raise RuntimeError(f"Groq upload {path.name} failed after {attempt} attempts: {cause}") from exc
            log.warning("Groq upload %s attempt %s failed: %s; retrying", path.name, attempt, cause)
            time.sleep(2 ** (attempt - 1))


def _request(path, key):
    boundary = uuid4().hex
    fields = {
        "model": MODEL,
        "response_format": "verbose_json",
        "timestamp_granularities[]": "word",
    }
    body = bytearray()
    for name, value in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'.encode())
    body.extend(path.read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    request = Request(ENDPOINT, data=body, headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    })
    with urlopen(request, timeout=300) as response:
        payload = json.load(response)
    if not isinstance(payload.get("words"), list):
        raise ValueError("Groq transcription response is missing word timestamps")
    return payload["words"]


def _recognize(batches, keys, rate, *, repair):
    output = {}
    with ThreadPoolExecutor(max_workers=len(batches)) as executor:
        futures = [executor.submit(_request_with_pool, path, keys) for path, _ in batches]
        for (_, spans), future in zip(batches, futures, strict=True):
            for word in future.result():
                text = word["word"].strip()
                start, end = (round(float(word[field]) * rate) for field in ("start", "end"))
                if not text or end <= start:
                    continue
                for left, right, source in spans:
                    if repair and not (left <= start < end <= right):
                        continue
                    lo, hi = max(left, start), min(right, end)
                    if lo < hi:
                        window = (source, source + right - left)
                        output.setdefault(window, []).append((text, lo + source - left, hi + source - left))
                        break
    return output


def _quality(words, total, rate):
    gaps = _gaps(words, total, rate)
    return len(gaps), sum(end - start for start, end in gaps)


def transcribe(task_id):
    keys = _keys()
    log.info("CloseRead Groq task=%s starting with %s configured accounts", task_id, len(keys))
    with db.connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT audio_url FROM product_closeread WHERE task_id=%s", (task_id,))
        row = cur.fetchone()
    if not row or not row[0]:
        raise ValueError(f"CloseRead task {task_id} has no source audio")
    audio_url = row[0]
    with TemporaryDirectory() as work:
        directory = Path(work)
        source = storage.download(audio_url, directory / "source.wav")
        with wave.open(str(source), "rb") as audio:
            rate, total = audio.getframerate(), audio.getnframes()
            frame_bytes = audio.getsampwidth() * audio.getnchannels()
            max_frames = (MAX_WAV_BYTES - 1024) // frame_bytes
            if total <= 0:
                raise ValueError(f"CloseRead task {task_id} has empty source audio")
            pauses = _pause_ranges(audio)
            initial = _split(0, total, max_frames, rate, pauses)
            batches = _write_batches(audio, initial, directory, max_frames)
            log.info("CloseRead Groq task=%s submitting %s initial audio shards", task_id, len(batches))
            first = _recognize(batches, keys, rate, repair=False)
            timeline = sorted((word for words in first.values() for word in words), key=lambda word: word[1])
            if not timeline:
                raise ValueError(f"Groq found no spoken words for CloseRead task {task_id}")
            for round_number in range(1, MAX_REPAIR_ROUNDS + 1):
                gaps = _gaps(timeline, total, rate)
                if not gaps:
                    break
                windows = [
                    cut for lo, hi in _repair_windows(gaps, total, pauses, rate)
                    for cut in _split(lo, hi, max_frames, rate, pauses)
                ]
                batches = _write_batches(audio, windows, directory, max_frames, separator=rate)
                repaired = _recognize(batches, keys, rate, repair=True)
                previous = _quality(timeline, total, rate)
                for (lo, hi), words in sorted(repaired.items()):
                    kept = [word for word in timeline if word[2] <= lo or word[1] >= hi]
                    candidate = sorted(kept + words, key=lambda word: word[1])
                    if _quality(candidate, total, rate) < _quality(timeline, total, rate):
                        timeline = candidate
                current = _quality(timeline, total, rate)
                log.info("CloseRead Groq task=%s repair round=%s gaps=%s -> %s", task_id,
                         round_number, previous[0], current[0])
                if current == previous:
                    break
    timeline = [{"text": text, "start": start / rate, "end": end / rate}
                for text, start, end in timeline if round(end * 1000 / rate) > round(start * 1000 / rate)]
    if not timeline:
        raise ValueError(f"Groq found no words with valid millisecond timestamps for {task_id}")
    return save_transcription(task_id, audio_url, total / rate, timeline, [{"words": timeline}],
                              engine="groq", model=MODEL, model_path=MODEL, language="und")


def main():
    from .worker import run_polling_worker

    _keys()
    run_polling_worker(lambda row: transcribe(row["task_id"]), sub_stage=SUB_STAGE)


if __name__ == "__main__":
    main()
