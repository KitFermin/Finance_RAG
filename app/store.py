"""ChromaDB — индексация, поиск, управление коллекциями."""

import re
import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from app.config import settings
from app.embeddings import get_embeddings


def index_documents(docs: list[Document], collection: str) -> int:
    Chroma.from_documents(documents=docs, embedding=get_embeddings(),
                          collection_name=_sanitize(collection), persist_directory=settings.chroma_dir)
    return len(docs)


def get_retriever(collection: str, k: int | None = None):
    s = Chroma(collection_name=_sanitize(collection), embedding_function=get_embeddings(),
               persist_directory=settings.chroma_dir)
    return s.as_retriever(search_type="similarity", search_kwargs={"k": k or settings.retriever_k})


def search(query: str, collection: str, k: int | None = None) -> list[Document]:
    s = Chroma(collection_name=_sanitize(collection), embedding_function=get_embeddings(),
               persist_directory=settings.chroma_dir)
    return s.similarity_search(query, k=k or settings.retriever_k)


def list_collections() -> list[str]:
    return [c.name for c in chromadb.PersistentClient(path=settings.chroma_dir).list_collections()]


def delete_collection(collection: str):
    chromadb.PersistentClient(path=settings.chroma_dir).delete_collection(_sanitize(collection))


def collection_count(collection: str) -> int:
    try:
        return chromadb.PersistentClient(path=settings.chroma_dir).get_collection(_sanitize(collection)).count()
    except Exception:
        return 0


def _sanitize(name: str) -> str:
    t = {'а':'a','б':'b','в':'v','г':'g','д':'d','е':'e','ё':'e','ж':'zh','з':'z','и':'i','й':'y',
         'к':'k','л':'l','м':'m','н':'n','о':'o','п':'p','р':'r','с':'s','т':'t','у':'u','ф':'f',
         'х':'kh','ц':'ts','ч':'ch','ш':'sh','щ':'sch','ъ':'','ы':'y','ь':'','э':'e','ю':'yu','я':'ya'}
    result = "".join(t.get(c, c) for c in name.lower())
    result = re.sub(r'[^a-zA-Z0-9._-]', '_', result)
    result = re.sub(r'_+', '_', result).strip('_.')
    if len(result) < 3:
        result = "doc_" + result
    return result[:512]
