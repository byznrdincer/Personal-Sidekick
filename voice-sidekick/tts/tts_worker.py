import requests
import time

from queue_service.redis_client import (
    text_redis,
    audio_redis,
    TEXT_QUEUE,
    AUDIO_QUEUE,
)

from tts.tts_normalizer import normalize_tts_text


URL = "http://127.0.0.1:8021/tts/stream"

SAMPLE_RATE = 24000
INITIAL_BUFFER_SECONDS = 1


while True:

    _, text = text_redis.brpop(TEXT_QUEUE)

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

        target_buffer_bytes = int(
            INITIAL_BUFFER_SECONDS
            * SAMPLE_RATE
            * 2
        )

        initial_buffer = bytearray()

        chunk_id = 0

        for audio_bytes in incoming:

            if audio_bytes:

                initial_buffer.extend(audio_bytes)

                print(
                    f"[BUFFER {chunk_id}] "
                    f"size={len(audio_bytes)} "
                    f"total={len(initial_buffer)} "
                    f"head={audio_bytes[:8].hex()}"
                )

                chunk_id += 1

            if len(initial_buffer) >= target_buffer_bytes:

                break


        print(
            f"[LATENCY] {time.time() - start:.2f} saniye"
        )


        if initial_buffer:

            print(
                "[REDIS PUSH BUFFER]",
                len(initial_buffer)
            )

            audio_redis.rpush(
                AUDIO_QUEUE,
                bytes(initial_buffer)
            )


        chunk_id = 0

        for audio_bytes in incoming:

            if audio_bytes:

                print(
                    f"[CHUNK {chunk_id}] "
                    f"size={len(audio_bytes)} "
                    f"head={audio_bytes[:8].hex()}"
                )

                print(
                    "[REDIS PUSH CHUNK]",
                    len(audio_bytes)
                )

                audio_redis.rpush(
                    AUDIO_QUEUE,
                    audio_bytes
                )

                chunk_id += 1