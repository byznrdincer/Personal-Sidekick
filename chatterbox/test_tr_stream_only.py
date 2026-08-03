import os
import queue
import threading
import time

try:
    import sounddevice as sd
    AUDIO_AVAILABLE = True
except ImportError:
    sd = None
    AUDIO_AVAILABLE = False
    print("sounddevice bulunamadı; canlı oynatma kapatıldı.")

import torch
import torchaudio as ta

from chatterbox.mtl_tts import ChatterboxMultilingualTTS


TEXT = (
    "Bugün saat üç buçukta önemli bir görüşmemiz var. "
    "Hazırlıklarını tamamladıktan sonra toplantı odasına gelmeyi unutma."
)
NORMAL_OUTPUT = "test_turkish_normal.wav"
SEED = int(os.environ.get("TTS_SEED", "1234"))
CHUNK_SIZE = 25
CONTEXT_WINDOW = int(os.environ.get("TTS_CONTEXT_WINDOW", "50"))
STREAM_OUTPUT = (
    f"test_turkish_streaming_seed_{SEED}"
    f"_context_{CONTEXT_WINDOW}.wav"
)


def play_audio_chunk(audio_chunk, sample_rate):
    """Fork tabanlı güvenli chunk oynatma."""
    if not AUDIO_AVAILABLE:
        return False

    try:
        audio_np = audio_chunk.squeeze().cpu().numpy()
        sd.play(audio_np, sample_rate)
        sd.wait()
        return True
    except Exception as error:
        print(f"Ses oynatma hatası; canlı oynatma kapatıldı: {error}")
        return False


def audio_player_worker(audio_queue, sample_rate):
    """Chunkları sırayla oynat; hata olsa bile kuyruğu tüket."""
    playback_enabled = AUDIO_AVAILABLE

    while True:
        audio_chunk = audio_queue.get()
        try:
            if audio_chunk is None:
                return

            if playback_enabled:
                playback_enabled = play_audio_chunk(
                    audio_chunk,
                    sample_rate,
                )
        except Exception as error:
            playback_enabled = False
            print(f"Audio worker hatası; üretim devam ediyor: {error}")
        finally:
            audio_queue.task_done()


device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Device:", device)

model = ChatterboxMultilingualTTS.from_pretrained(
    device=device,
    t3_model="v3",
)

print("\nStreaming Türkçe üretim başlıyor...")
torch.manual_seed(SEED)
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
        context_window=CONTEXT_WINDOW,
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

print("\nTÜRKÇE STREAMING TESTİ TAMAMLANDI")
