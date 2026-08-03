import os
import tempfile
import threading
import uuid

import torch
import torchaudio as ta
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from chatterbox.mtl_tts import ChatterboxMultilingualTTS


app = FastAPI()

device = "mps" if torch.backends.mps.is_available() else "cpu"
AUDIO_PROMPT_PATH = os.environ.get("VOICE_REFERENCE_PATH", "/app/sidekick_reference_full.wav")
print(f"[chatterbox] using device: {device}")

model = ChatterboxMultilingualTTS.from_pretrained(
    device=device,
    t3_model="v3",
)

# Aynı model üzerinde iki üretimin aynı anda başlamasını engeller.
generation_lock = threading.Lock()


class TTSRequest(BaseModel):
    text: str


def remove_file(path):
    try:
        os.remove(path)
    except OSError:
        pass


@app.post("/tts")
def tts(request: TTSRequest):
    output_path = (
        tempfile.gettempdir()
        + f"/chatterbox_{uuid.uuid4().hex}.wav"
    )

    with generation_lock:
        wav = model.generate(
            request.text,
            language_id="tr",
            audio_prompt_path=AUDIO_PROMPT_PATH,
        )

    ta.save(
        output_path,
        wav.cpu(),
        model.sr,
    )

    return FileResponse(
        output_path,
        media_type="audio/wav",
        filename="speech.wav",
        background=BackgroundTask(remove_file, output_path),
    )


@app.post("/tts/stream")
def tts_stream(request: TTSRequest):
    """Sesi üretildikçe PCM16 parçaları hâlinde gönder."""

    def pcm_chunks():
        with generation_lock, torch.inference_mode():
            for audio_chunk, metrics in model.generate_stream(
                text=request.text,
                language_id="tr",
                audio_prompt_path=AUDIO_PROMPT_PATH,
                exaggeration=0.50,
                cfg_weight=0.30,
                temperature=0.8,
                repetition_penalty=1.0,
                top_p=1.0,
                chunk_size=25,
                context_window=5,
                fade_duration=0.02,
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