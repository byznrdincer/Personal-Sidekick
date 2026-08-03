import asyncio
import os
import queue
import threading
import uuid

import requests
import sounddevice as sd
from langchain.messages import AIMessageChunk

from sidekick.agent import build_agent


TTS_URL = "http://127.0.0.1:8002/tts/stream"
SAMPLE_RATE = 24000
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
                split_at = self.text.rfind(" ", 0, MAX_SENTENCE_CHARS)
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


def find_output_device(requested_name):
    if not requested_name:
        raise RuntimeError(
            "TTS_OUTPUT_DEVICE belirtilmedi. "
            "Ses yanlışlıkla MacBook hoparlöründen çalınmayacak."
        )

    for index, device in enumerate(sd.query_devices()):
        if (
            device["max_output_channels"] > 0
            and requested_name.lower() in device["name"].lower()
        ):
            return index

    raise RuntimeError(
        f"Ses çıkışı bulunamadı: {requested_name}"
    )


def tts_worker(sentence_queue, output_device):
    audio_stream = None

    try:
        while True:
            sentence = sentence_queue.get()

            try:
                if sentence is None:
                    return

                print(f"\n[TTS BAŞLADI] {sentence}")

                if audio_stream is None:
                    audio_stream = sd.RawOutputStream(
                        samplerate=SAMPLE_RATE,
                        channels=1,
                        dtype="int16",
                        device=output_device,
                        latency="low",
                    )
                    audio_stream.start()

                with requests.post(
                    TTS_URL,
                    json={"text": sentence},
                    stream=True,
                    timeout=(10, 300),
                ) as response:
                    response.raise_for_status()

                    for audio_bytes in response.iter_content(
                        chunk_size=4096
                    ):
                        if audio_bytes:
                            audio_stream.write(audio_bytes)

                print("[TTS BİTTİ]")

            except Exception as error:
                print(f"\n[TTS HATASI] {error}")

            finally:
                sentence_queue.task_done()

    finally:
        if audio_stream is not None:
            audio_stream.stop()
            audio_stream.close()


async def main():
    output_name = os.environ.get("TTS_OUTPUT_DEVICE", "").strip()
    output_device = find_output_device(output_name)

    print(
        "Ses çıkışı:",
        sd.query_devices(output_device)["name"],
    )

    try:
        response = requests.get(
            "http://127.0.0.1:8002/docs",
            timeout=2,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            "Chatterbox streaming sunucusu çalışmıyor. "
            "Önce 8002 portundaki sunucuyu başlat."
        ) from error

    sentence_queue = queue.Queue()
    worker = threading.Thread(
        target=tts_worker,
        args=(sentence_queue, output_device),
        daemon=True,
    )
    worker.start()

    print("Agent hazırlanıyor...")
    agent = await build_agent()

    buffer = SentenceBuffer()
    config = {
        "configurable": {
            "thread_id": f"agent-tts-test-{uuid.uuid4().hex}"
        }
    }

    print("\nLLM streaming başlıyor:\n")

    async for chunk in agent.astream(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Gerçek zamanlı sesli asistanların nasıl "
                        "çalıştığını iki kısa Türkçe cümleyle açıkla."
                    ),
                }
            ]
        },
        config=config,
        stream_mode=["messages", "updates"],
        version="v2",
    ):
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
            print(f"\n\n[TTS KUYRUĞUNA EKLENDİ] {sentence}\n")
            sentence_queue.put(sentence)

    remaining = buffer.flush()
    if remaining:
        print(f"\n\n[TTS KUYRUĞUNA EKLENDİ - SON] {remaining}")
        sentence_queue.put(remaining)

    print("\n\nLLM üretimi tamamlandı, TTS kuyruğu bekleniyor...")

    await asyncio.to_thread(sentence_queue.join)

    sentence_queue.put(None)
    await asyncio.to_thread(sentence_queue.join)
    worker.join(timeout=2)

    print("\nLLM + TTS PIPELINE TESTİ TAMAMLANDI")


if __name__ == "__main__":
    asyncio.run(main())
