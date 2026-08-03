
import asyncio
import uuid

from langchain.messages import AIMessageChunk

from sidekick.agent import build_agent


MIN_SENTENCE_CHARS = 20
MAX_SENTENCE_CHARS = 140


class SentenceBuffer:
    def __init__(self):
        self.text = ""

    def add(self, token_text):
        self.text += token_text
        ready = []

        while True:
            split_at = None

            for index, character in enumerate(self.text):
                if (
                    character in ".!?"
                    and index + 1 >= MIN_SENTENCE_CHARS
                ):
                    split_at = index + 1
                    break

            if split_at is None and len(self.text) >= MAX_SENTENCE_CHARS:
                split_at = self.text.rfind(" ", 0, MAX_SENTENCE_CHARS)
                if split_at <= 0:
                    split_at = MAX_SENTENCE_CHARS

            if split_at is None:
                break

            sentence = self.text[:split_at].strip()
            self.text = self.text[split_at:].lstrip()

            if sentence:
                ready.append(sentence)

        return ready

    def flush(self):
        remaining = self.text.strip()
        self.text = ""
        return remaining


async def main():
    print("Agent hazırlanıyor...")
    agent = await build_agent()

    buffer = SentenceBuffer()
    config = {
        "configurable": {
            "thread_id": f"text-stream-test-{uuid.uuid4().hex}"
        }
    }

    print("\nLLM streaming başlıyor:\n")

    async for chunk in agent.astream(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Gerçek zamanlı sesli asistanların nasıl "
                        "çalıştığını iki kısa Türkçe cümleyle açıkla."
                    ),
                }
            ]
        },
        config=config,
        stream_mode=["messages", "updates"],
        version="v2",
    ):
        if chunk["type"] != "messages":
            continue

        token, metadata = chunk["data"]

        if not isinstance(token, AIMessageChunk):
            continue

        token_text = token.text
        if not token_text:
            continue

        print(token_text, end="", flush=True)

        for sentence in buffer.add(token_text):
            print(f"\n\n[TTS HAZIR] {sentence}\n")

    remaining = buffer.flush()
    if remaining:
        print(f"\n\n[TTS HAZIR - SON] {remaining}")

    print("\n\nLLM STREAMING TESTİ TAMAMLANDI")


if __name__ == "__main__":
    asyncio.run(main())
