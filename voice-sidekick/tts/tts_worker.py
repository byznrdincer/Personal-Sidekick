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

    queue_time = time.time()

    print(
        f"\n[TTS START] {queue_time:.3f}"
    )

    print(
        f"[ORIGINAL] chars={len(text)} "
        f"| words={len(text.split())} "
        f"| {repr(text)}"
    )

    text = normalize_tts_text(text)

    print(
        f"[NORMALIZED] chars={len(text)} "
        f"| words={len(text.split())} "
        f"| {repr(text)}"
    )

    start = time.time()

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

            generation_time = time.time() - start

            audio_seconds = (
                len(audio_bytes) / 2 / 24000
            )

            rtf = generation_time / audio_seconds

            print(
                f"[GENERATION] "
                f"{generation_time:.2f} saniye"
            )

            print(
                f"[AUDIO] "
                f"{audio_seconds:.2f} saniye"
            )

            print(
                f"[RTF] "
                f"{rtf:.2f}"
            )

            print(
                f"[REDIS PUSH] "
                f"{len(audio_bytes)} byte"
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