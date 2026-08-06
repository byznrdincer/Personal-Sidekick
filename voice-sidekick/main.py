import os
import subprocess

from dotenv import load_dotenv

load_dotenv()

from llm.llm_worker import chat


def start_tts_worker():

    env = os.environ.copy()
    env["PYTHONPATH"] = "."

    return subprocess.Popen(
        [
            "python",
            "tts/tts_worker.py"
        ],
        env=env
    )


def main():

    print("[MAIN] TTS worker başlatılıyor...")

    tts_process = start_tts_worker()

    print("[MAIN] Sistem hazır.")

    try:

        while True:

            text = input("Sen: ")

            chat(text)

    except KeyboardInterrupt:

        print("\n[MAIN] Sistem kapatılıyor...")

        tts_process.terminate()


if __name__ == "__main__":
    main()