import requests
import time

from queue_service.redis_client import redis_client, TEXT_QUEUE
from tts.audio_player import ContinuousAudioPlayer
from tts.tts_normalizer import normalize_tts_text


URL = "http://127.0.0.1:8021/tts/stream"

SAMPLE_RATE = 24000
INITIAL_BUFFER_SECONDS = 1

player = ContinuousAudioPlayer()

buffer_initialized = False


while True:

    _, text = redis_client.brpop(TEXT_QUEUE)

    start = time.time()

    print(f"[ORIGINAL] {text}")

    text = normalize_tts_text(text)

    print(f"[NORMALIZED] {text}")

    with requests.post(

        URL,

        json={
            "text": text
        },

        stream=True,

    ) as response:

        response.raise_for_status()

        incoming = response.iter_content(
            chunk_size=16384
        )

        if not buffer_initialized:

            target_buffer_bytes = int(
                INITIAL_BUFFER_SECONDS
                * SAMPLE_RATE
                * 2
            )

            initial_buffer = bytearray()

            for audio_bytes in incoming:

                if audio_bytes:

                    initial_buffer.extend(
                        audio_bytes
                    )

                    print(
                        "[BUFFER]",
                        len(initial_buffer)
                    )

                if len(initial_buffer) >= target_buffer_bytes:

                    break

            print(f"[LATENCY] {time.time() - start:.2f} saniye")

            player.start()

            if initial_buffer:

                player.add_audio(
                    bytes(initial_buffer)
                )

            buffer_initialized = True

        for audio_bytes in incoming:

            if audio_bytes:

                player.add_audio(
                    audio_bytes
                )