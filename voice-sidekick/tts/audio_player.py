import queue
import time

import numpy as np
import sounddevice as sd


MIN_QUEUE_SIZE = 3


class ContinuousAudioPlayer:

    def __init__(self, sample_rate=24000):

        self.sample_rate = sample_rate

        self.audio_queue = queue.Queue()

        self.current_chunk = None
        self.current_position = 0

        self.stream = None

        self.started = False

    def start(self):

        def callback(
            outdata,
            frames,
            time_info,
            status
        ):

            if status:
                print("[STATUS]", status)

            output = np.zeros(
                frames,
                dtype=np.float32
            )

            filled = 0

            while filled < frames:

                if (
                    self.current_chunk is None
                    or
                    self.current_position >= len(self.current_chunk)
                ):

                    try:

                        self.current_chunk = (
                            self.audio_queue.get(
                                timeout=0.5
                            )
                        )

                        self.current_position = 0

                    except queue.Empty:

                        # print("[UNDERRUN]")

                        outdata[:, 0] = output
                        return

                remaining = (
                    len(self.current_chunk)
                    - self.current_position
                )

                needed = frames - filled

                take = min(
                    remaining,
                    needed
                )

                output[
                    filled:filled + take
                ] = (
                    self.current_chunk[
                        self.current_position:
                        self.current_position + take
                    ]
                )

                self.current_position += take

                filled += take

            outdata[:, 0] = output

        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=callback,
            blocksize=4096,
        )

    def add_audio(self, pcm_bytes):

        audio = (
            np.frombuffer(
                pcm_bytes,
                dtype=np.int16
            )
            .astype(np.float32)
            / 32768.0
        )

        self.audio_queue.put(audio)

        print(
            "[QUEUE]",
            self.audio_queue.qsize()
        )

        if (
            not self.started
            and self.audio_queue.qsize() >= MIN_QUEUE_SIZE
        ):

            # print("[PLAYER START]")

            self.stream.start()

            self.started = True

    def stop(self):

        while (

            not self.audio_queue.empty()

            or

            (
                self.current_chunk is not None
                and
                self.current_position < len(self.current_chunk)
            )

        ):

            time.sleep(0.05)

        if self.stream:

            self.stream.stop()
            self.stream.close()