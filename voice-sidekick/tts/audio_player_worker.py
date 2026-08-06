from queue_service.redis_client import (
    audio_redis,
    AUDIO_QUEUE,
)

from tts.audio_player import ContinuousAudioPlayer


player = ContinuousAudioPlayer(
    prebuffer_seconds=3.0
)

player.start()

print("[AUDIO] Worker hazır")


while True:

    _, audio_bytes = audio_redis.blpop(
        AUDIO_QUEUE
    )

    print(
        "[REDIS AUDIO]",
        len(audio_bytes)
    )

    player.add_audio(
        audio_bytes
    )