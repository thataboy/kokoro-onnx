# server.py
import asyncio, time, hashlib, json, os
from collections import OrderedDict
from typing import Dict, List, Tuple, Optional
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import subprocess
import numpy as np
from kokoro_onnx import Kokoro

# -------------------------------
# Config
# -------------------------------
SAMPLE_RATE = 24000
CHANNELS = 1
BITRATE = 24000   # bits/sec, Opus target
VBR_MODE = "constrained"  # or "on", "off"
MAX_SEGMENTS = 2000       # hard cap of segments in RAM
SEG_TTL_SECS = 2 * 60 * 60  # optional: 2 hours

kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")

ALLOW_ORIGINS = [
    # Replace with your real extension ID
    "chrome-extension://jmdjihmehhonlcpankjkcmkocbbkcgdb",
    "http://127.0.0.1:9090",
    "http://localhost:9090",
]


def kokoro_tts(text: str, voice: str, speed: float) -> np.ndarray:
    """
    Return int16 PCM mono at SAMPLE_RATE.
    """
    samples, sample_rate = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
    # If Kokoro returns stereo, down-mix
    if samples.ndim > 1 and samples.shape[1] > 1:
        samples = samples.mean(axis=1)

    # Convert float32 → int16 if needed
    if samples.dtype != np.int16:
        # Kokoro usually outputs float32 in range [-1, 1]
        samples = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)

    # Resample if necessary (should not be needed for 24 kHz model)
    if sample_rate != SAMPLE_RATE:
        # You can use scipy or soundfile for resampling if needed,
        # but typically Kokoro returns 24000 Hz already.
        raise ValueError(f"Unexpected sample_rate {sample_rate}, expected {SAMPLE_RATE}")

    return samples


# -------------------------------
# Opus encoding via ffmpeg (stdin->stdout)
# -------------------------------
def pcm16_to_ogg(pcm_int16: np.ndarray, sample_rate: int = SAMPLE_RATE,
                 bitrate: int = BITRATE, vbr: str = VBR_MODE) -> bytes:
    """
    Encodes int16 mono PCM to Ogg Opus using ffmpeg via pipes.
    No disk writes.
    """
    assert pcm_int16.dtype == np.int16
    # ffmpeg command
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
        "-c:a", "libopus",
        "-b:a", f"{bitrate}",         # in bits/s; ffmpeg handles no 'kbps' suffix OK
        "-vbr", vbr,                  # constrained / on / off
        "-application", "voip",       # 'voip' often best for speech; try 'audio' if preferred
        "-f", "ogg", "pipe:1"
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        out, _ = proc.communicate(pcm_int16.tobytes(), timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg encoding failed")
    return out


# -------------------------------
# In-memory LRU for segments
# Key: sha1(voice|speed|sr|text) -> bytes
# -------------------------------
class SegmentBytes:
    __slots__ = ("data", "created", "last_hit", "approx_dur")

    def __init__(self, data: bytes, approx_dur: float):
        self.data = data
        self.created = time.time()
        self.last_hit = self.created
        self.approx_dur = approx_dur


class LRUCache:
    def __init__(self, max_items: int = MAX_SEGMENTS):
        self.max_items = max_items
        self.store: "OrderedDict[str, SegmentBytes]" = OrderedDict()

    def get(self, key: str) -> Optional[SegmentBytes]:
        item = self.store.get(key)
        if item is not None:
            item.last_hit = time.time()
            self.store.move_to_end(key)
        return item

    def set(self, key: str, value: SegmentBytes):
        if key in self.store:
            self.store.move_to_end(key)
        self.store[key] = value
        self._evict_if_needed()

    def _evict_if_needed(self):
        while len(self.store) > self.max_items:
            self.store.popitem(last=False)

    def purge_ttl(self, ttl_secs: int):
        if ttl_secs <= 0:
            return
        now = time.time()
        to_delete = [k for k, v in self.store.items() if now - v.created > ttl_secs]
        for k in to_delete:
            self.store.pop(k, None)


SEG_CACHE = LRUCache(MAX_SEGMENTS)

# Map manifest_id -> list of keys (sentence keys)
MANIFESTS: Dict[str, List[str]] = {}
ONE_OFF: Dict[str, str] = {}   # id -> segment key


# -------------------------------
# Models
# -------------------------------
class SentenceIn(BaseModel):
    i: int
    text: str


class BatchIn(BaseModel):
    voice: str
    speed: float = 1.0
    sample_rate: int = SAMPLE_RATE
    bitrate: int = BITRATE
    vbr: str = VBR_MODE
    sentences: List[SentenceIn]


class OneIn(BaseModel):
    voice: str
    speed: float = 1.0
    sample_rate: int = SAMPLE_RATE
    bitrate: int = BITRATE
    vbr: str = VBR_MODE
    text: str


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOW_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

VOICES = [
    "af_heart",
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
    "ff_siwis"
]


@app.get("/health")
def health():
    return {"ok": True, "time": time.time()}


@app.get("/voices")
def voices():
    return VOICES


def seg_key(voice: str, speed: float, sr: int, text: str) -> str:
    h = hashlib.sha1()
    h.update(f"{voice}|{speed}|{sr}|{text}".encode("utf-8"))
    return h.hexdigest()


def manifest_id_for(batch: BatchIn) -> str:
    h = hashlib.sha1()
    # Ensure stable identity for same inputs
    j = json.dumps({
        "voice": batch.voice,
        "speed": batch.speed,
        "sr": batch.sample_rate,
        "bitrate": batch.bitrate,
        "vbr": batch.vbr,
        "sentences": [s.text for s in batch.sentences],
    }, ensure_ascii=False).encode("utf-8")
    h.update(j)
    return h.hexdigest()[:16]


def approx_duration_seconds(pcm_int16: np.ndarray, sr: int) -> float:
    return len(pcm_int16) / float(sr)


async def synth_one_to_cache(voice: str, speed: float, sr: int, text: str,
                             bitrate: int, vbr: str) -> Tuple[str, SegmentBytes]:
    key = seg_key(voice, speed, sr, text)
    cached = SEG_CACHE.get(key)
    if cached:
        return key, cached
    # Synthesize (run in thread to avoid blocking loop)
    loop = asyncio.get_running_loop()
    pcm = await loop.run_in_executor(None, kokoro_tts, text, voice, speed)
    if pcm.dtype != np.int16:
        pcm = pcm.astype(np.int16)
    if sr != SAMPLE_RATE:
        # TODO: resample if your synth returns a different SR.
        # For simplicity, assume kokoro returns SAMPLE_RATE.
        pass
    dur = approx_duration_seconds(pcm, sr)

    # Encode to Ogg Opus (also off main thread)
    def _encode():
        return pcm16_to_ogg(pcm, sample_rate=sr, bitrate=bitrate, vbr=vbr)

    ogg_bytes = await loop.run_in_executor(None, _encode)
    seg = SegmentBytes(ogg_bytes, approx_dur=dur)
    SEG_CACHE.set(key, seg)
    return key, seg


@app.post("/synthesize_batch")
async def synthesize_batch(batch: BatchIn):
    mid = manifest_id_for(batch)

    # If we already built this exact manifest, reuse the keys
    keys = MANIFESTS.get(mid)
    if not keys:
        keys = []
        # Ensure deterministic order by sentence index
        sent_list = sorted(batch.sentences, key=lambda s: s.i)
        for s in sent_list:
            # This await completes before the next begins -> sequential
            key, _seg = await synth_one_to_cache(
                batch.voice, batch.speed, batch.sample_rate,
                s.text, batch.bitrate, batch.vbr
            )
            keys.append(key)
        MANIFESTS[mid] = keys

    # Build response segments; if a segment was evicted, client can re-hit later
    segments = []
    for idx, key in enumerate(keys):
        seg = SEG_CACHE.get(key)
        segments.append({
            "i": idx,
            "url": f"/audio/{mid}/{idx}",
            "approx_dur": (seg.approx_dur if seg else None),
            "size": (len(seg.data) if seg else None),
        })

    return JSONResponse({
        "manifest_id": mid,
        "segments": segments,
        "meta": {
            "voice": batch.voice,
            "speed": batch.speed,
            "sr": batch.sample_rate,
            "bitrate": batch.bitrate,
            "vbr": batch.vbr,
        }
    })


@app.post("/synthesize_one")
async def synthesize_one(inp: OneIn):
    key, seg = await synth_one_to_cache(inp.voice, inp.speed, inp.sample_rate,
                                        inp.text, inp.bitrate, inp.vbr)
    oid = hashlib.sha1(f"{key}|one".encode()).hexdigest()[:16]
    ONE_OFF[oid] = key
    return JSONResponse({
        "url": f"/audio/one/{oid}",
        "approx_dur": seg.approx_dur,
        "size": len(seg.data)
    })


@app.get("/audio/one/{oid}")
async def get_audio_one(oid: str):
    key = ONE_OFF.get(oid)
    if not key:
        raise HTTPException(status_code=404, detail="Segment not found")
    seg = SEG_CACHE.get(key)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment evicted")
    return Response(content=seg.data, media_type="audio/ogg",
                    headers={"Cache-Control": "no-store, must-revalidate"})


@app.get("/audio/{manifest_id}/{index}")
async def get_audio_manifest(manifest_id: str, index: int):
    keys = MANIFESTS.get(manifest_id)
    if not keys or index < 0 or index >= len(keys):
        raise HTTPException(status_code=404, detail="Segment not found")
    key = keys[index]
    seg = SEG_CACHE.get(key)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment evicted")
    return Response(content=seg.data, media_type="audio/ogg",
                    headers={
                        # Avoid browser disk cache if you want zero writes:
                        "Cache-Control": "no-store, must-revalidate"
                    })


# Optional: periodic TTL purge (keeps RAM tidy)
async def ttl_purger():
    while True:
        await asyncio.sleep(600)  # every 10 min
        SEG_CACHE.purge_ttl(SEG_TTL_SECS)


@app.on_event("startup")
async def startup():
    try:
        _ = kokoro_tts("ok", voice=VOICES[0], speed=1.0)
    except Exception:
        pass
    asyncio.create_task(ttl_purger())