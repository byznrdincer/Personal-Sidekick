"""
Chatterbox PCM parçalarını tamamlanmış WAV beklemeden WebRTC'ye gönderen test.
Mevcut voice_conversation.py ve app_conversation.py değiştirilmez.
"""

import asyncio
import os
import tempfile
import threading
import time
import uuid

import numpy as np
import requests
import soundfile as sf
from fastrtc import ReplyOnPause, Stream

from app_conversation import ask_agent, transcribe_audio


TTS_STREAM_URL = "http://127.0.0.1:8002/tts/stream"
TTS_SAMPLE_RATE = 24000
WEBRTC_FRAME_SECONDS = 0.10
WEBRTC_FRAME_BYTES = int(
    TTS_SAMPLE_RATE * WEBRTC_FRAME_SECONDS * 2
)


class AsyncAgentRunner:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(
            target=self._run_loop,
            name="sidekick-streaming-agent-loop",
            daemon=True,
        )
        self.thread.start()

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run(self, coroutine):
        future = asyncio.run_coroutine_threadsafe(
            coroutine,
            self.loop,
        )
        return future.result()


agent_runner = AsyncAgentRunner()
turn_lock = threading.Lock()


def save_input_audio(audio):
    sample_rate, samples = audio
    samples = np.asarray(samples)

    if samples.ndim == 2:
        if samples.shape[0] <= 2:
            samples = samples.mean(axis=0)
        else:
            samples = samples.mean(axis=1)

    input_path = os.path.join(
        tempfile.gettempdir(),
        f"sidekick_webrtc_stream_input_{uuid.uuid4().hex}.wav",
    )

    sf.write(
        input_path,
        np.squeeze(samples),
        int(sample_rate),
    )
    return input_path


def pcm16_to_webrtc_frame(pcm_bytes):
    usable_length = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_length <= 0:
        return None

    samples = np.frombuffer(
        pcm_bytes[:usable_length],
        dtype="<i2",
    ).astype(np.float32)

    samples /= 32768.0

    return (
        TTS_SAMPLE_RATE,
        samples.reshape(1, -1),
    )


def yield_streaming_tts(text):
    """
    Chatterbox PCM cevabını 100 ms'lik WebRTC ses frame'lerine dönüştürür.
    """
    pending = bytearray()

    with requests.post(
        TTS_STREAM_URL,
        json={"text": text},
        stream=True,
        timeout=(10, 300),
    ) as response:
        response.raise_for_status()

        for audio_bytes in response.iter_content(chunk_size=4096):
            if not audio_bytes:
                continue

            pending.extend(audio_bytes)

            while len(pending) >= WEBRTC_FRAME_BYTES:
                frame_bytes = bytes(
                    pending[:WEBRTC_FRAME_BYTES]
                )
                del pending[:WEBRTC_FRAME_BYTES]

                frame = pcm16_to_webrtc_frame(frame_bytes)
                if frame is not None:
                    yield frame

    if pending:
        frame = pcm16_to_webrtc_frame(bytes(pending))
        if frame is not None:
            yield frame


def voice_reply(audio):
    """
    WebRTC mikrofon -> faster-whisper -> Sidekick
    -> Chatterbox PCM streaming -> WebRTC ses
    """
    with turn_lock:
        total_started = time.perf_counter()
        input_path = save_input_audio(audio)

        try:
            stt_started = time.perf_counter()
            test_text = os.environ.get(
                "WEBRTC_TEST_TEXT",
                "",
            ).strip()

            if test_text:
                user_text = test_text
                stt_source = "sabit test metni"
            else:
                user_text = transcribe_audio(input_path)
                stt_source = "faster-whisper"

            print(
                f"[WEBRTC PERF] {stt_source}: "
                f"{time.perf_counter() - stt_started:.2f}s | "
                f'text="{user_text}"'
            )
        finally:
            try:
                os.remove(input_path)
            except OSError:
                pass

        if not user_text:
            print("[WEBRTC] Konuşma anlaşılamadı.")
            return

        agent_started = time.perf_counter()
        answer, approval_needed, _, _ = agent_runner.run(
            ask_agent(
                user_text,
                conversation_mode=True,
            )
        )

        print(
            "[WEBRTC PERF] Agent: "
            f"{time.perf_counter() - agent_started:.2f}s | "
            f'answer="{answer}"'
        )

        if approval_needed:
            answer = (
                "Bu işlem kullanıcı onayı gerektiriyor. "
                "Normal Sidekick ekranından onaylayabilir "
                "veya reddedebilirsin."
            )

        tts_started = time.perf_counter()

        try:
            yield from yield_streaming_tts(answer)
        except Exception as error:
            print(f"[WEBRTC TTS HATASI] {error}")
            return

        print(
            "[WEBRTC PERF] Streaming TTS: "
            f"{time.perf_counter() - tts_started:.2f}s"
        )

        print(
            "[WEBRTC PERF] Toplam tur: "
            f"{time.perf_counter() - total_started:.2f}s"
        )


stream = Stream(
    handler=ReplyOnPause(
        voice_reply,
        can_interrupt=False,
    ),
    modality="audio",
    mode="send-receive",
)


if __name__ == "__main__":
    print(
        "[webrtc] Streaming TTS testi: "
        "http://127.0.0.1:7862"
    )

    stream.ui.launch(
        server_name="127.0.0.1",
        server_port=7862,
    )
