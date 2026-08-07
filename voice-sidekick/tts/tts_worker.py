import requests
import time

from queue_service.redis_client import (
    text_redis,
    audio_redis,
    TEXT_QUEUE,
    AUDIO_QUEUE,
)

from tts.tts_normalizer import normalize_tts_text

URL = "http://127.0.0.1:8021/tts/fast"


while True:

    _, text = text_redis.brpop(TEXT_QUEUE)

    start = time.time()

    print(f"[ORIGINAL] {text}")

    text = normalize_tts_text(text)

    print(f"[NORMALIZED] {text}")

    try:

        with requests.post(
            URL,
            json={
                "text": text
            },
            timeout=120,
        ) as response:

            response.raise_for_status()

            audio_bytes = response.content

            print(
                f"[LATENCY] {time.time() - start:.2f} saniye"
            )

            print(
                "[REDIS PUSH]",
                len(audio_bytes)
            )

            audio_redis.rpush(
                AUDIO_QUEUE,
                audio_bytes
            )

    except Exception as e:

        print(
            "[TTS ERROR]",
            str(e)
        )