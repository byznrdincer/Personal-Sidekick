import queue
import threading
import time

import sounddevice as sd
import torch
import torchaudio as ta

from chatterbox.mtl_tts import ChatterboxMultilingualTTS


TEXT = (
    "Merhaba, bugün sizinle gerçek zamanlı Türkçe ses üretimi "
    "üzerine kısa bir deneme yapıyoruz."
)
NORMAL_OUTPUT = "test_turkish_normal.wav"
STREAM_OUTPUT = "test_turkish_streaming.wav"
CHUNK_SIZE = 25


def audio_player_worker(audio_queue, sample_rate):
    """Play completed audio chunks in their generation order."""
    while True:
        audio_chunk = audio_queue.get()
        try:
            if audio_chunk is None:
                return
            audio_np = audio_chunk.squeeze().cpu().numpy()
            sd.play(audio_np, sample_rate)
            sd.wait()
        finally:
            audio_queue.task_done()


device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Device:", device)

model = ChatterboxMultilingualTTS.from_pretrained(
    device=device,
    t3_model="v3",
)

print("\n1) Normal Türkçe üretim başlıyor...")
torch.manual_seed(1234)
normal_start = time.time()
normal_wav = model.generate(
    TEXT,
    language_id="tr",
    exaggeration=0.50,
    cfg_weight=0.30,
    temperature=0.8,
    repetition_penalty=1.0,
    min_p=0.05,
    top_p=1.0,
)
normal_time = time.time() - normal_start
normal_duration = normal_wav.shape[-1] / model.sr
ta.save(NORMAL_OUTPUT, normal_wav.cpu(), model.sr)

print(f"Normal üretim süresi: {normal_time:.3f}s")
print(f"Normal ses süresi: {normal_duration:.3f}s")
print(f"Normal RTF: {normal_time / normal_duration:.3f}")
print(f"Kaydedildi: {NORMAL_OUTPUT}")

print("\n2) Streaming Türkçe üretim başlıyor...")
torch.manual_seed(1234)
audio_queue = queue.Queue()
audio_thread = threading.Thread(
    target=audio_player_worker,
    args=(audio_queue, model.sr),
    daemon=True,
)
audio_thread.start()

streamed_chunks = []
last_metrics = None

try:
    for audio_chunk, metrics in model.generate_stream(
        text=TEXT,
        language_id="tr",
        exaggeration=0.50,
        cfg_weight=0.30,
        temperature=0.8,
        repetition_penalty=1.0,
        top_p=1.0,
        chunk_size=CHUNK_SIZE,
        context_window=50,
        fade_duration=0.02,
        print_metrics=True,
    ):
        last_metrics = metrics
        streamed_chunks.append(audio_chunk)
        audio_queue.put(audio_chunk.clone())
        chunk_duration = audio_chunk.shape[-1] / model.sr
        print(
            f"Ses parçası {metrics.chunk_count} alındı: "
            f"{chunk_duration:.3f}s"
        )
finally:
    audio_queue.join()
    audio_queue.put(None)
    audio_queue.join()
    audio_thread.join(timeout=2)

if streamed_chunks:
    streaming_wav = torch.cat(streamed_chunks, dim=-1)
    ta.save(STREAM_OUTPUT, streaming_wav.cpu(), model.sr)
    print(f"Kaydedildi: {STREAM_OUTPUT}")
    print(f"Toplam parça: {len(streamed_chunks)}")
    if last_metrics is not None:
        print(
            "İlk ses gecikmesi: "
            f"{last_metrics.latency_to_first_chunk:.3f}s"
        )
        print(f"Streaming RTF: {last_metrics.rtf:.3f}")
else:
    print("Streaming ses parçası üretilemedi.")

print("\nTÜRKÇE NORMAL/STREAMING TESTİ TAMAMLANDI")
