import time

import redis
import requests

from queue_service.redis_client import (
    text_redis,
    audio_redis,
    TEXT_QUEUE,
    AUDIO_QUEUE,
    PLAYBACK_QUEUE_SECONDS_KEY,
)

from tts.tts_normalizer import normalize_tts_text


URL = "http://127.0.0.1:8021/tts/fast"

MAX_QUEUE_SECONDS = 25.0


def wait_for_headroom():

    while True:

        try:
            raw = text_redis.get(
                PLAYBACK_QUEUE_SECONDS_KEY
            )

        except redis.exceptions.RedisError as e:

            print(
                f"[REDIS ERROR] "
                f"headroom kontrolü: {e}"
            )

            time.sleep(1)
            continue

        print(f"[HEADROOM CHECK] raw={raw}")

        remaining = float(raw) if raw else 0.0

        if remaining <= MAX_QUEUE_SECONDS:
            return

        print(
            f"[BACKPRESSURE] "
            f"queue={remaining:.2f}s, bekleniyor..."
        )

        time.sleep(0.3)


def main():

    while True:

        try:
            result = text_redis.brpop(
                TEXT_QUEUE,
                timeout=5
            )

        except redis.exceptions.RedisError as e:

            print(
                f"[REDIS ERROR] "
                f"brpop: {e} — devam ediliyor"
            )

            time.sleep(1)
            continue

        if result is None:
            continue

        _, text = result

        wait_for_headroom()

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

        except redis.exceptions.RedisError as e:

            print(
                "[REDIS ERROR] audio push:",
                str(e)
            )

        except Exception as e:

            print(
                "[TTS ERROR]",
                str(e)
            )


if __name__ == "__main__":
    main()