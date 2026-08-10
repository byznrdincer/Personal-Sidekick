import threading
import time

import redis

from queue_service.redis_client import (
    audio_redis,
    text_redis,
    AUDIO_QUEUE,
    PLAYBACK_QUEUE_SECONDS_KEY,
)

from tts.audio_player import ContinuousAudioPlayer


player = ContinuousAudioPlayer(
    prebuffer_seconds=0.2
)

player.start()

print("[AUDIO] Worker hazır")


def report_queue_status():
    while True:
        try:
            text_redis.set(
                PLAYBACK_QUEUE_SECONDS_KEY,
                str(player.remaining_seconds())
            )
        except redis.exceptions.RedisError as e:
            print("[REPORT ERROR]", repr(e))
        time.sleep(0.3)


threading.Thread(target=report_queue_status, daemon=True).start()


while True:

    try:
        result = audio_redis.blpop(AUDIO_QUEUE, timeout=5)
    except redis.exceptions.RedisError as e:
        print(f"[REDIS ERROR] blpop: {e} — devam ediliyor")
        time.sleep(1)
        continue

    if result is None:
        continue

    _, audio_bytes = result

    print(
        "[REDIS AUDIO]",
        len(audio_bytes)
    )

    player.add_audio(
        audio_bytes
    )