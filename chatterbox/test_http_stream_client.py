
import os

import requests
import sounddevice as sd


URL = "http://127.0.0.1:8002/tts/stream"
TEXT = (
    "Merhaba Beyzanur, sesli asistanımız artık cevabın tamamını "
    "beklemeden konuşmaya başlayabiliyor."
)

SAMPLE_RATE = 24000
CHANNELS = 1
SAMPLE_WIDTH = 2
BUFFER_SECONDS = float(
    os.environ.get("TTS_INITIAL_BUFFER_SECONDS", "3")
)


def find_output_device():
    requested_name = os.environ.get("TTS_OUTPUT_DEVICE")

    if requested_name:
        for index, device in enumerate(sd.query_devices()):
            if (
                device["max_output_channels"] > 0
                and requested_name.lower() in device["name"].lower()
            ):
                return index
        raise RuntimeError(
            f"Ses aygıtı bulunamadı: {requested_name}"
        )

    output_device = sd.default.device[1]
    if output_device is None or output_device < 0:
        raise RuntimeError("Ses çıkışı seçilmemiş.")

    return output_device


output_device = find_output_device()
print("Ses çıkışı:", sd.query_devices(output_device)["name"])
print("Streaming isteği gönderildi...")

target_buffer_bytes = int(
    BUFFER_SECONDS * SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH
)

with requests.post(URL, json={"text": TEXT}, stream=True) as response:
    response.raise_for_status()
    incoming = response.iter_content(chunk_size=4096)
    initial_buffer = bytearray()

    for audio_bytes in incoming:
        if audio_bytes:
            initial_buffer.extend(audio_bytes)

        if len(initial_buffer) >= target_buffer_bytes:
            break

    buffered_seconds = (
        len(initial_buffer)
        / (SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH)
    )
    print(f"Oynatma başlıyor; buffer: {buffered_seconds:.2f}s")

    with sd.RawOutputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        device=output_device,
        latency="low",
    ) as audio_stream:
        if initial_buffer:
            audio_stream.write(bytes(initial_buffer))

        for audio_bytes in incoming:
            if audio_bytes:
                audio_stream.write(audio_bytes)

print("Bufferlı streaming tamamlandı.")
