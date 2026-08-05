import time
import wave

import numpy as np
import requests
import sounddevice as sd


TEXT = (
    "Merhaba, bugün sizinle gerçek zamanlı Türkçe ses üretimi "
    "üzerine kısa bir deneme yapıyoruz."
)

STREAM_URL = "http://127.0.0.1:8021/tts/stream"
OUTPUT_FILE = "test_turkish_streaming_h200.wav"

DEFAULT_SAMPLE_RATE = 24000
NETWORK_READ_BYTES = 48000
PREBUFFER_SECONDS = 0.25


def main():

    print("H200 streaming testi başlıyor...")

    request_started = time.perf_counter()

    try:

        response = requests.post(
            STREAM_URL,
            json={"text": TEXT},
            stream=True,
            timeout=(10, 300),
        )

        response.raise_for_status()

    except requests.RequestException as e:

        print(f"[BAĞLANTI HATASI] {e}")
        return

    sample_rate = int(
        response.headers.get(
            "X-Sample-Rate",
            DEFAULT_SAMPLE_RATE,
        )
    )

    channels = int(
        response.headers.get(
            "X-Channels",
            1,
        )
    )

    audio_format = response.headers.get(
        "X-Audio-Format",
        "pcm_s16le",
    )

    print(f"HTTP durum kodu: {response.status_code}")
    print(f"Sample rate: {sample_rate}")
    print(f"Channels: {channels}")
    print(f"Format: {audio_format}")

    received_pcm = bytearray()
    playback_buffer = bytearray()

    first_byte_time = None
    playback_started = False

    network_piece_count = 0
    played_sample_count = 0

    prebuffer_bytes = int(
        sample_rate
        * channels
        * 2
        * PREBUFFER_SECONDS
    )

    try:

        with sd.OutputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype="float32",
            latency="high",
        ) as output_stream:

            print("[PLAYER] Hazır")

            for network_data in response.iter_content(
                chunk_size=NETWORK_READ_BYTES
            ):

                if not network_data:
                    continue

                if first_byte_time is None:

                    first_byte_time = time.perf_counter()

                    print(
                        f"İlk ses verisi: "
                        f"{first_byte_time - request_started:.3f}s"
                    )

                network_piece_count += 1

                print(
                    f"\n[DEBUG] paket={network_piece_count}"
                )

                print(
                    f"[DEBUG] byte={len(network_data)}"
                )

                print(
                    f"[DEBUG] ilk16={network_data[:16]}"
                )

                received_pcm.extend(network_data)
                playback_buffer.extend(network_data)

                usable_byte_count = (
                    len(playback_buffer) // 2
                ) * 2

                if not playback_started:

                    if usable_byte_count < prebuffer_bytes:

                        print(
                            f"[BUFFER] "
                            f"{usable_byte_count}/"
                            f"{prebuffer_bytes}"
                        )

                        continue

                    playback_started = True

                    print(
                        "[PLAYER] Canlı oynatma başladı"
                    )

                if usable_byte_count == 0:
                    continue

                pcm_bytes = bytes(
                    playback_buffer[:usable_byte_count]
                )

                del playback_buffer[:usable_byte_count]

                pcm16 = np.frombuffer(
                    pcm_bytes,
                    dtype="<i2",
                )

                print(
                    f"[PCM] "
                    f"min={pcm16.min()} "
                    f"max={pcm16.max()}"
                )

                audio_float = (
                    pcm16.astype(np.float32)
                    / 32768.0
                )

                print(
                    f"[FLOAT] "
                    f"min={audio_float.min():.3f} "
                    f"max={audio_float.max():.3f}"
                )

                if channels == 1:

                    audio_float = audio_float.reshape(
                        -1,
                        1,
                    )

                else:

                    audio_float = audio_float.reshape(
                        -1,
                        channels,
                    )

                output_stream.write(audio_float)

                played_sample_count += (
                    len(pcm16) // channels
                )

                print(
                    f"[PLAY] "
                    f"süre="
                    f"{len(pcm16) / channels / sample_rate:.3f}s"
                )

            usable_byte_count = (
                len(playback_buffer) // 2
            ) * 2

            if usable_byte_count > 0:

                pcm16 = np.frombuffer(
                    bytes(
                        playback_buffer[
                            :usable_byte_count
                        ]
                    ),
                    dtype="<i2",
                )

                audio_float = (
                    pcm16.astype(np.float32)
                    / 32768.0
                )

                if channels == 1:

                    audio_float = audio_float.reshape(
                        -1,
                        1,
                    )

                else:

                    audio_float = audio_float.reshape(
                        -1,
                        channels,
                    )

                output_stream.write(audio_float)

            output_stream.stop()

    except sd.PortAudioError as e:

        print(f"[SES HATASI] {e}")

        print(sd.query_devices())

        return

    with wave.open(
        OUTPUT_FILE,
        "wb",
    ) as wav_file:

        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(received_pcm)

    total_audio_seconds = (
        played_sample_count / sample_rate
    )

    total_elapsed = (
        time.perf_counter()
        - request_started
    )

    print(f"\nKaydedildi: {OUTPUT_FILE}")
    print(
        f"Toplam ağ parçası: "
        f"{network_piece_count}"
    )

    print(
        f"Toplam ses süresi: "
        f"{total_audio_seconds:.3f}s"
    )

    print(
        f"Toplam süre: "
        f"{total_elapsed:.3f}s"
    )

    print(
        "\nH200 → MAC TESTİ TAMAMLANDI"
    )


if __name__ == "__main__":
    main()