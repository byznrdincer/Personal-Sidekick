from queue_service.redis_client import audio_redis
from tts.audio_player import ContinuousAudioPlayer


VOXCPM2_AUDIO_QUEUE = "voxcpm2_audio_queue"

player = ContinuousAudioPlayer(
    sample_rate=48000,
    prebuffer_seconds=0.2,
)

player.start()

print("[VOXCPM2 AUDIO] Worker hazır")


while True:
    _, audio_bytes = audio_redis.blpop(
        VOXCPM2_AUDIO_QUEUE
    )

    print(
        "[VOXCPM2 REDIS AUDIO]",
        len(audio_bytes),
    )

    player.add_audio(audio_bytes)
