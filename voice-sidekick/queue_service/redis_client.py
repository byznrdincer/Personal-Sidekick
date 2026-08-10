import redis


text_redis = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=True,
    socket_keepalive=True,
    health_check_interval=15,
)

audio_redis = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=False,
    socket_keepalive=True,
    health_check_interval=15,
)


TEXT_QUEUE = "text_queue"
AUDIO_QUEUE = "audio_queue"

PLAYBACK_QUEUE_SECONDS_KEY = "playback_queue_seconds"