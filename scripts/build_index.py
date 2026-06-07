import sys
import argparse
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

from config import (
    STORAGE_DIR, CHROMA_COLLECTION,
    OLLAMA_BASE_URL, LLM_MODEL, EMBED_MODEL, EMBED_DIMENSIONS,
    SIMILARITY_TOP_K,
)
from scripts.load_and_chunk import load_documents, parse_nodes


def configure_settings():
    """Set global LlamaIndex Settings."""
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=120.0,
        system_prompt="Answer only using the provided context. If the answer is not in the context, say 'I don't know'.",
    )
    Settings.embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
        embed_batch_size=10,
    )
    print(f"[settings] LLM={LLM_MODEL}  Embed={EMBED_MODEL}")


def get_chroma_store(storage_dir: Path = STORAGE_DIR, collection: str = CHROMA_COLLECTION):
    """Return (chroma_client, vector_store) pair."""
    client = chromadb.PersistentClient(path=str(storage_dir))
    chroma_collection = client.get_or_create_collection(
        name=collection,
        metadata={"hnsw:space": "cosine"},   # cosine similarity
    )
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    return client, vector_store


def build_index(rebuild: bool = False):
    """
    Build (or reload) the VectorStoreIndex.
    Returns the index object.
    """
    configure_settings()

    if rebuild and STORAGE_DIR.exists():
        print("[build] --rebuild flag: wiping existing index …")
        shutil.rmtree(STORAGE_DIR)
        STORAGE_DIR.mkdir(parents=True)

    client, vector_store = get_chroma_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Check if collection already has data
    chroma_col = client.get_collection(CHROMA_COLLECTION)
    existing_count = chroma_col.count()

    if existing_count > 0 and not rebuild:
        print(f"[build] Found {existing_count} existing vectors. Loading index …")
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            storage_context=storage_context,
        )
    else:
        print("[build] Building index from scratch …")
        documents = load_documents()
        nodes     = parse_nodes(documents)
        index = VectorStoreIndex(
            nodes,
            storage_context=storage_context,
            show_progress=True,
        )
        print(f"[build] ✅ Indexed {len(nodes)} nodes → {STORAGE_DIR}")

    return index


def get_query_engine(index, top_k: int = SIMILARITY_TOP_K, response_mode: str = "compact"):
    """
    Return a query engine with MetadataReplacementPostProcessor
    so sentence windows are restored at retrieval time.
    """
    from llama_index.core.postprocessor import MetadataReplacementPostProcessor

    query_engine = index.as_query_engine(
        similarity_top_k=top_k,
        node_postprocessors=[
            MetadataReplacementPostProcessor(target_metadata_key="window"),
        ],
        response_mode=response_mode,
        streaming=False,
    )
    return query_engine


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true",
                        help="Wipe existing index and rebuild from scratch")
    args = parser.parse_args()

    idx = build_index(rebuild=args.rebuild)
    print("\n✅ Index ready.")
    qe  = get_query_engine(idx)
    # Quick smoke test
    resp = qe.query("Summarize the main topics in these documents.")
    print("\n--- Smoke test response ---")
    print(resp.response)
