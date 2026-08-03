from dotenv import load_dotenv

load_dotenv()

COLLECTION_NAME = "sidekick_notes"


def search_notes(query: str, k: int = 5):
    """Kullanıcının kişisel notlarında semantik arama yapar.

    NOT: Qdrant servisi şu an devre dışı, bu yüzden bu fonksiyon
    boş sonuç dönüyor. RAG özelliği ileride Qdrant eklenince
    tekrar aktif edilebilir.
    """
    return []
