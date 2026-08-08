import os
import tempfile
import threading
import time
import uuid

import torch
import torchaudio as ta
from fastapi import FastAPI, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from chatterbox.mtl_tts import ChatterboxMultilingualTTS

app = FastAPI()

REFERENCE_AUDIO = os.environ.get(
    "VOICE_REFERENCE_PATH",
    "/app/voice_reference.wav",
)

# Device seçimi

if torch.cuda.is_available():
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.12)

elif torch.backends.mps.is_available():
    device = "mps"

else:
    device = "cpu"

print(f"[chatterbox] using device: {device}")

# Model yalnızca bir kez yüklenir.

model = ChatterboxMultilingualTTS.from_pretrained(
    device=device,
    t3_model="v3",
)

print("[chatterbox] preparing reference voice once...")

prepare_started = time.perf_counter()

model.prepare_conditionals(
    REFERENCE_AUDIO,
    exaggeration=0.50,
)

if device == "cuda":
    torch.cuda.synchronize()
elif device == "mps":
    torch.mps.synchronize()

print(
    "[chatterbox] reference ready in "
    f"{time.perf_counter() - prepare_started:.2f}s"
)

generation_lock = threading.Lock()


class TTSRequest(BaseModel):
    text: str


def remove_file(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _sync_device():
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _run_generate(text, temperature, repetition_penalty):
    with generation_lock, torch.inference_mode():
        wav = model.generate(
            text,
            language_id="tr",
            exaggeration=0.50,
            cfg_weight=0.30,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
        )
        _sync_device()

    return wav


@app.post("/tts")
def tts(request: TTSRequest):

    output_path = os.path.join(
        tempfile.gettempdir(),
        f"chatterbox_{uuid.uuid4().hex}.wav",
    )

    started = time.perf_counter()

    with generation_lock, torch.inference_mode():

        wav = model.generate(
            request.text,
            language_id="tr",
            exaggeration=0.50,
            cfg_weight=0.30,
            temperature=0.8,
            repetition_penalty=1.0,
        )

        _sync_device()

    ta.save(
        output_path,
        wav.cpu(),
        model.sr,
    )

    elapsed = time.perf_counter() - started
    audio_seconds = wav.shape[-1] / float(model.sr)

    print(
        f"[chatterbox] text={len(request.text)} chars | "
        f"audio={audio_seconds:.2f}s | "
        f"generation={elapsed:.2f}s"
    )

    return FileResponse(
        output_path,
        media_type="audio/wav",
        filename="speech.wav",
        background=BackgroundTask(remove_file, output_path),
    )


@app.post("/tts/stream")
def tts_stream(request: TTSRequest):

    def pcm_chunks():

        with generation_lock, torch.inference_mode():

            for audio_chunk, metrics in model.generate_stream(
                text=request.text,
                language_id="tr",
                exaggeration=0.50,
                cfg_weight=0.50,
                temperature=0.3,
                repetition_penalty=1.0,
                top_p=1.0,
                chunk_size=10,
                context_window=10,
                fade_duration=0.0,
                print_metrics=True,
            ):

                pcm16 = (
                    audio_chunk
                    .squeeze()
                    .clamp(-1.0, 1.0)
                    .mul(32767)
                    .to(torch.int16)
                    .cpu()
                    .contiguous()
                )

                yield pcm16.numpy().tobytes()

    return StreamingResponse(
        pcm_chunks(),
        media_type="application/octet-stream",
        headers={
            "X-Audio-Format": "pcm_s16le",
            "X-Sample-Rate": str(model.sr),
            "X-Channels": "1",
            "Cache-Control": "no-cache",
        },
    )


@app.post("/tts/fast")
def tts_fast(request: TTSRequest):

    started = time.perf_counter()

    text = request.text
    word_count = len(text.split())

    print(f"[REQUEST] chars={len(text)} | words={word_count}")
    print(f"[TEXT] {repr(text[:200])}")

    # Normal konuşma hızında kelime başına ~0.55-0.65s ses beklenir.
    # Bunun çok üstü, modelin EOS'u kaçırıp step limitine (1000) çarptığının işareti.
    expected_max_seconds = max(word_count * 0.65, 2.0)

    wav = _run_generate(text, temperature=0.8, repetition_penalty=1.0)
    audio_seconds = wav.shape[-1] / float(model.sr)

    if audio_seconds > expected_max_seconds * 3:
        print(
            f"[chatterbox/fast] ANOMALI tespit edildi: "
            f"audio={audio_seconds:.2f}s beklenen~{expected_max_seconds:.2f}s, "
            f"retry ediliyor"
        )

        wav = _run_generate(text, temperature=0.6, repetition_penalty=1.3)
        audio_seconds = wav.shape[-1] / float(model.sr)

        if audio_seconds > expected_max_seconds * 3:
            print(
                f"[chatterbox/fast] RETRY DE ANOMALI: audio={audio_seconds:.2f}s"
            )

    pcm16 = (
        wav.squeeze()
        .clamp(-1.0, 1.0)
        .mul(32767)
        .to(torch.int16)
        .cpu()
        .contiguous()
        .numpy()
        .tobytes()
    )

    elapsed = time.perf_counter() - started
    rtf = elapsed / audio_seconds if audio_seconds > 0 else 0.0

    print(
        f"[chatterbox/fast] chars={len(text)} | words={word_count} | "
        f"audio={audio_seconds:.2f}s | generation={elapsed:.2f}s | RTF={rtf:.2f}"
    )
    print(f"[PCM SIZE] {len(pcm16)} byte")

    return Response(
        content=pcm16,
        media_type="application/octet-stream",
        headers={
            "X-Audio-Format": "pcm_s16le",
            "X-Sample-Rate": str(model.sr),
            "X-Channels": "1",
        },
    )