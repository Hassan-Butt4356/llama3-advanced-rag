import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.readers.file import PDFReader, PandasCSVReader, PandasExcelReader

from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, WINDOW_SIZE


def load_documents(data_dir: Path = DATA_DIR):
    """
    Load all supported files from data_dir.
    Returns a flat list of LlamaIndex Document objects.
    """
    if not any(data_dir.iterdir()):
        raise FileNotFoundError(
            f"No files found in '{data_dir}'. "
            "Add PDF, CSV, or XLSX files and try again."
        )

    file_extractor = {
        ".pdf":  PDFReader(),
        ".csv":  PandasCSVReader(concat_rows=False),   # each row = 1 doc
        ".xlsx": PandasExcelReader(concat_rows=False),
        ".xls":  PandasExcelReader(concat_rows=False),
    }

    reader = SimpleDirectoryReader(
        input_dir=str(data_dir),
        file_extractor=file_extractor,
        recursive=True,
        filename_as_id=True,         # file path becomes doc id
    )

    documents = reader.load_data()
    print(f"[load] Loaded {len(documents)} document(s) from {data_dir}")
    return documents


def parse_nodes(documents):
    """
    Parse documents into sentence-window nodes.

    SentenceWindowNodeParser splits text into individual sentences,
    then attaches a surrounding window of sentences as metadata.
    At query time, MetadataReplacementPostProcessor swaps the matched
    sentence back out for the full window — giving the LLM more context
    without inflating the index.
    """
    parser = SentenceWindowNodeParser.from_defaults(
        window_size=WINDOW_SIZE,
        window_metadata_key="window",          # key stored in metadata
        original_text_metadata_key="original_text",
    )

    nodes = parser.get_nodes_from_documents(documents, show_progress=True)
    print(f"[chunk] Parsed {len(nodes)} node(s) "
          f"(window_size={WINDOW_SIZE}, ~{CHUNK_SIZE} tok chunks)")
    return nodes


if __name__ == "__main__":
    docs  = load_documents()
    nodes = parse_nodes(docs)
    print(f"\n✅ Done. {len(nodes)} nodes ready for indexing.")
    # Quick peek at first node
    if nodes:
        print("\n--- Sample node ---")
        print(nodes[0].get_content()[:300])
        print("metadata keys:", list(nodes[0].metadata.keys()))
