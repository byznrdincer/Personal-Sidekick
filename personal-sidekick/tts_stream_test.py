"""
tts_stream_test.py

Amaç: Chatterbox'ın /tts/stream endpoint'inden gelen ham PCM sesin
Gradio arayüzünde GERÇEKTEN parça parça (streaming) çalıp çalmadığını
izole şekilde test etmek. Agent, todos, onay akışı gibi hiçbir şey yok
— sadece metin -> streaming ses.

Çalıştırma (container içinde ya da lokal, aynı network'te chatterbox
servisine erişilebiliyorsa):

    python tts_stream_test.py

Varsayılan olarak 7861 portunda açılır (ana Sidekick app'iyle çakışmasın
diye 7860 değil).

Ortam değişkenleri:
    CHATTERBOX_URL   -> varsayılan http://127.0.0.1:8001
    TTS_STREAM_PORT  -> varsayılan 7861
"""

import os

import gradio as gr
import numpy as np
import requests

CHATTERBOX_URL = os.environ.get("CHATTERBOX_URL", "http://127.0.0.1:8001")
TTS_STREAM_PORT = int(os.environ.get("TTS_STREAM_PORT", "7861"))
TTS_SAMPLE_RATE = 24000


def stream_tts(text: str):
    """Chatterbox /tts/stream'den gelen ham int16 PCM baytlarını
    Gradio streaming Audio component'i için (sample_rate, numpy array)
    parçaları halinde yield eder."""

    if not text or not text.strip():
        yield None
        return

    with requests.post(
        f"{CHATTERBOX_URL}/tts/stream",
        json={"text": text},
        stream=True,
        timeout=300,
    ) as response:
        response.raise_for_status()

        leftover = b""
        first_chunk_yielded = False

        for raw_chunk in response.iter_content(chunk_size=4096):
            if not raw_chunk:
                continue

            data = leftover + raw_chunk

            # int16 = 2 byte; tek sayı byte kalırsa bir sonraki parçaya sakla
            usable_len = len(data) - (len(data) % 2)
            leftover = data[usable_len:]

            if usable_len == 0:
                continue

            audio_array = np.frombuffer(data[:usable_len], dtype=np.int16)

            if audio_array.size:
                first_chunk_yielded = True
                yield (TTS_SAMPLE_RATE, audio_array)

        if not first_chunk_yielded:
            raise gr.Error(
                "Chatterbox /tts/stream hiçbir ses baytı döndürmedi. "
                "CHATTERBOX_URL doğru mu ve servis ayakta mı kontrol et."
            )


with gr.Blocks(title="TTS Streaming Test") as demo:
    gr.Markdown("# TTS Streaming Test")
    gr.Markdown(
        "Bu ekran yalnızca Chatterbox `/tts/stream` -> tarayıcı akışını "
        "test eder. Agent, todos, onay akışı burada yok."
    )

    text_in = gr.Textbox(
        label="Metin",
        value=(
            "Merhaba Beyzanur, bu bir streaming testidir. "
            "Cevabın tamamı beklenmeden ses parça parça oynatılmaya "
            "başlamalı."
        ),
        lines=3,
    )

    send_btn = gr.Button("Seslendir (stream)", variant="primary")

    audio_out = gr.Audio(
        label="Streaming çıktı",
        streaming=True,
        autoplay=True,
        interactive=False,
    )

    status = gr.Markdown("")

    def on_click(text):
        return text

    send_btn.click(
        lambda: "Streaming başladı, hoparlörü kontrol et...",
        inputs=[],
        outputs=[status],
    ).then(
        stream_tts,
        inputs=[text_in],
        outputs=[audio_out],
    )


if __name__ == "__main__":
    print(f"Chatterbox URL: {CHATTERBOX_URL}")
    demo.launch(server_name="0.0.0.0", server_port=TTS_STREAM_PORT)
