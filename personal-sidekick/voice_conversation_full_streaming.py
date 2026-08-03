"""
LLM streaming, cümle buffer'ı, Chatterbox streaming ve WebRTC birleşik testi.
Mevcut uygulama dosyalarını değiştirmez.
"""

import asyncio
import os
import queue
import tempfile
import threading
import time
import uuid

import numpy as np
import requests
import soundfile as sf
from fastrtc import ReplyOnPause, Stream
from langchain.messages import AIMessageChunk

from app_conversation import transcribe_audio
from sidekick.agent import build_agent


TTS_STREAM_URL = "http://127.0.0.1:8002/tts/stream"
TTS_SAMPLE_RATE = 24000
WEBRTC_FRAME_SECONDS = 0.10
WEBRTC_FRAME_BYTES = int(
    TTS_SAMPLE_RATE * WEBRTC_FRAME_SECONDS * 2
)

MIN_SENTENCE_CHARS = 20
MAX_SENTENCE_CHARS = 240


class SentenceBuffer:
    def __init__(self):
        self.text = ""

    def add(self, token_text):
        self.text += token_text
        ready = []

        while True:
            split_at = None

            for index, character in enumerate(self.text):
                if (
                    character in ".!?"
                    and index + 1 >= MIN_SENTENCE_CHARS
                ):
                    split_at = index + 1
                    break

            if split_at is None and len(self.text) >= MAX_SENTENCE_CHARS:
                split_at = self.text.rfind(
                    " ",
                    0,
                    MAX_SENTENCE_CHARS,
                )
                if split_at <= 0:
                    split_at = MAX_SENTENCE_CHARS

            if split_at is None:
                break

            sentence = self.text[:split_at].strip()
            self.text = self.text[split_at:].lstrip()

            if sentence:
                ready.append(sentence)

        return ready

    def flush(self):
        remaining = self.text.strip()
        self.text = ""
        return remaining


class StreamingAgentRunner:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(
            target=self._run_loop,
            name="full-streaming-agent-loop",
            daemon=True,
        )
        self.thread.start()

        print("[AGENT] Streaming agent hazırlanıyor...")
        self.agent = asyncio.run_coroutine_threadsafe(
            build_agent(),
            self.loop,
        ).result()
        print("[AGENT] Streaming agent hazır.")

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def _stream(
        self,
        user_text,
        sentence_queue,
        cancel_event,
    ):
        buffer = SentenceBuffer()

        agent_message = (
            f"{user_text}\n\n"
            "[SİSTEM NOTU: Bu istek sesli konuşma modundan geldi. "
            "Yanıtını doğal Türkçeyle ve en fazla iki kısa cümleyle ver.]"
        )

        config = {
            "configurable": {
                "thread_id": f"webrtc-stream-{uuid.uuid4().hex}"
            }
        }

        try:
            async for chunk in self.agent.astream(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": agent_message,
                        }
                    ]
                },
                config=config,
                stream_mode=["messages", "updates"],
                version="v2",
            ):
                if cancel_event.is_set():
                    break

                if chunk["type"] != "messages":
                    continue

                token, metadata = chunk["data"]

                if not isinstance(token, AIMessageChunk):
                    continue

                token_text = token.text
                if not token_text:
                    continue

                print(token_text, end="", flush=True)

                for sentence in buffer.add(token_text):
                    sentence_queue.put(
                        ("sentence", sentence)
                    )

            remaining = buffer.flush()
            if remaining and not cancel_event.is_set():
                sentence_queue.put(
                    ("sentence", remaining)
                )

        except Exception as error:
            sentence_queue.put(
                ("error", str(error))
            )

        finally:
            sentence_queue.put(("done", None))

    def start(
        self,
        user_text,
        sentence_queue,
        cancel_event,
    ):
        return asyncio.run_coroutine_threadsafe(
            self._stream(
                user_text,
                sentence_queue,
                cancel_event,
            ),
            self.loop,
        )


print("[AGENT] Başlatılıyor...")
agent_runner = StreamingAgentRunner()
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
        f"sidekick_full_stream_{uuid.uuid4().hex}.wav",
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


def yield_streaming_tts(text, cancel_event):
    pending = bytearray()

    with requests.post(
        TTS_STREAM_URL,
        json={"text": text},
        stream=True,
        timeout=(10, 300),
    ) as response:
        response.raise_for_status()

        for audio_bytes in response.iter_content(chunk_size=4096):
            if cancel_event.is_set():
                return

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

    if pending and not cancel_event.is_set():
        frame = pcm16_to_webrtc_frame(bytes(pending))
        if frame is not None:
            yield frame


def voice_reply(audio):
    with turn_lock:
        total_started = time.perf_counter()
        input_path = save_input_audio(audio)

        try:
            test_text = os.environ.get(
                "WEBRTC_TEST_TEXT",
                "",
            ).strip()

            if test_text:
                user_text = test_text
                print(
                    f'[WEBRTC TEST] Sabit metin: "{user_text}"'
                )
            else:
                user_text = transcribe_audio(input_path)

        finally:
            try:
                os.remove(input_path)
            except OSError:
                pass

        if not user_text:
            return

        sentence_queue = queue.Queue()
        cancel_event = threading.Event()

        print("\n[LLM STREAMING BAŞLADI]\n")

        agent_future = agent_runner.start(
            user_text,
            sentence_queue,
            cancel_event,
        )

        sentence_count = 0

        try:
            while True:
                item_type, value = sentence_queue.get()

                if item_type == "done":
                    break

                if item_type == "error":
                    print(f"\n[LLM HATASI] {value}")
                    break

                if item_type != "sentence":
                    continue

                sentence_count += 1
                print(
                    f"\n\n[TTS CÜMLESİ {sentence_count}] "
                    f"{value}\n"
                )

                yield from yield_streaming_tts(
                    value,
                    cancel_event,
                )

                print(
                    f"[TTS CÜMLESİ {sentence_count} TAMAMLANDI]"
                )

        finally:
            cancel_event.set()

        try:
            agent_future.result(timeout=5)
        except Exception:
            pass

        print(
            "\n[TOPLAM TUR] "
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
        "[webrtc] Tam streaming testi: "
        "http://127.0.0.1:7863"
    )

    stream.ui.launch(
        server_name="127.0.0.1",
        server_port=7863,
    )
