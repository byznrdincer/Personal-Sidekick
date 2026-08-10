import re
import threading

from queue_service.redis_client import (
    text_redis,
    TEXT_QUEUE,
)


MIN_WORDS = 4
MAX_WORDS = 12
FLUSH_TIMEOUT = 0.4

SENTENCE_ENDINGS = ".!?"
PHRASE_ENDINGS = ",;"


class SentenceBuffer:

    def __init__(self):
        self.buffer = ""
        self.lock = threading.Lock()
        self.flush_timer = None

    def add(self, token):
        if not token:
            return

        with self.lock:
            self.buffer += token

            # Yeni token geldiği için eski timeout geçersizdir.
            self._cancel_timer_locked()

            # Buffer içinde gönderilebilecek parçaları çıkar.
            self._process_buffer_locked()

            # Gönderilmemiş metin kaldıysa timeout başlat.
            if self.buffer.strip():
                self._start_timer_locked()

    def _process_buffer_locked(self):
        while self.buffer.strip():

            # 1. Tamamlanmış cümle varsa gönder.
            split_index = self._find_sentence_boundary()

            if split_index is not None:
                self._send_locked(split_index)
                continue

            # 2. En az 4 kelimeden sonra virgül veya
            # noktalı virgül varsa gönder.
            split_index = self._find_phrase_boundary()

            if split_index is not None:
                self._send_locked(split_index)
                continue

            # 3. En fazla 12 tamamlanmış kelime bekle.
            split_index = self._find_max_word_boundary()

            if split_index is not None:
                self._send_locked(split_index)
                continue

            break

    def _find_sentence_boundary(self):
        for index, char in enumerate(self.buffer):

            if char in SENTENCE_ENDINGS:
                return index + 1

        return None

    def _find_phrase_boundary(self):
        for index, char in enumerate(self.buffer):

            if char not in PHRASE_ENDINGS:
                continue

            candidate = self.buffer[:index + 1]

            if self._word_count(candidate) >= MIN_WORDS:
                return index + 1

        return None

    def _find_max_word_boundary(self):
        matches = list(
            re.finditer(r"\S+", self.buffer)
        )

        if len(matches) < MAX_WORDS:
            return None

        boundary = matches[MAX_WORDS - 1].end()

        # On ikinci kelimenin sonundan sonra henüz
        # başka bir karakter gelmediyse kelime tamamlanmamış
        # olabilir.
        #
        # Örnek:
        # "söyle" + "miş"
        #
        # Bu durumda sonraki tokenı bekle.
        if boundary >= len(self.buffer):
            return None

        # Kelimeden sonra gerçek bir boşluk yoksa bölme.
        if not self.buffer[boundary].isspace():
            return None

        return boundary

    def _find_timeout_boundary(self):
        """
        Timeout sırasında son kelimeyi göndermeyerek
        kelimenin token ortasında bölünmesini engeller.

        Örnek buffer:
            "yardım alması gerektiğini söyle"

        Gönderilen:
            "yardım alması gerektiğini"

        Buffer'da kalan:
            "söyle"

        Sonraki token "miş." olduğunda:
            "söylemiş." olarak birleşir.
        """

        whitespace_matches = list(
            re.finditer(r"\s+", self.buffer)
        )

        if not whitespace_matches:
            return None

        # Buffer'daki son boşluğa kadar olan bölüm güvenlidir.
        boundary = whitespace_matches[-1].start()

        candidate = self.buffer[:boundary].strip()

        if self._word_count(candidate) < MIN_WORDS:
            return None

        return boundary

    def _start_timer_locked(self):
        self.flush_timer = threading.Timer(
            FLUSH_TIMEOUT,
            self._flush_on_timeout,
        )

        self.flush_timer.daemon = True
        self.flush_timer.start()

    def _cancel_timer_locked(self):
        if self.flush_timer is not None:
            self.flush_timer.cancel()
            self.flush_timer = None

    def _flush_on_timeout(self):
        with self.lock:
            self.flush_timer = None

            # Timeout sırasında yalnızca kesin olarak
            # tamamlanmış kelimeleri gönder.
            split_index = self._find_timeout_boundary()

            if split_index is not None:
                self._send_locked(split_index)

            # Buffer'da gönderilmemiş bir bölüm kaldıysa
            # yeni timeout başlat.
            if self.buffer.strip():
                self._start_timer_locked()

    def _send_locked(self, split_index):
        chunk = self.buffer[:split_index].strip()

        self.buffer = (
            self.buffer[split_index:].lstrip()
        )

        if not chunk:
            return

        text_redis.lpush(
            TEXT_QUEUE,
            chunk,
        )

        print(
            f"\n[REDIS PHRASE] "
            f"words={self._word_count(chunk)} "
            f"| chars={len(chunk)} "
            f"| {chunk!r}"
        )

    @staticmethod
    def _word_count(text):
        return len(text.split())

    def flush(self):
        with self.lock:
            self._cancel_timer_locked()

            # LLM cevabı tamamen bittiği için burada
            # kalan kelimenin tamamlandığı kesindir.
            if self.buffer.strip():
                self._send_locked(
                    len(self.buffer)
                )