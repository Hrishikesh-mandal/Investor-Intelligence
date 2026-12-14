# import os
# from pathlib import Path

# from langchain_core.documents import Document
# from langchain_experimental.text_splitter import SemanticChunker

# from dotenv import load_dotenv
# load_dotenv()



# def read_markdown(markdown_file: str) -> str:
#     """
#     Read markdown content.

#     Args:
#         markdown_file: Markdown file path.

#     Returns:
#         Markdown content.
#     """
#     return Path(markdown_file).read_text(encoding="utf-8")


# def chunk_markdown(
#     markdown_file: str,
#     embeddings
# ) -> list[Document]:
#     """
#     Generate semantic chunks from markdown.

#     Args:
#         markdown_file: Markdown file path.
#         embeddings: Azure OpenAI embedding model.

#     Returns:
#         List of semantic chunks.
#     """
#     markdown_content = read_markdown(markdown_file)

#     splitter = SemanticChunker(
#         embeddings=embeddings,
#         breakpoint_threshold_type="percentile"
#     )

#     return splitter.create_documents([markdown_content])


# if __name__ == "__main__":
#     import sys

#     # Make the project root importable when running this file directly.
#     project_root = Path(__file__).resolve().parent.parent
#     sys.path.append(str(project_root))

#     from embeddings.fastembed_embeddings import get_embeddings

#     markdown_file = project_root / "data" / "markdown" / "2024_Apple-1.md"

#     chunks = chunk_markdown(
#         markdown_file=str(markdown_file),
#         embeddings=get_embeddings()
#     )

#     print(f"Generated {len(chunks)} chunks\n")

#     for index, chunk in enumerate(chunks[:3]):
#         print("=" * 80)
#         print(f"Chunk {index + 1}")
#         print("=" * 80)
#         print(chunk.page_content[:1000])
#         print()


import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from dotenv import load_dotenv
load_dotenv()

# Chunking settings (override in .env if needed)
#   CHUNK_STRATEGY       "markdown" (default, fast) or "semantic" (embedding-based, slow)
#   CHUNK_MAX_CHARS      maximum characters per chunk (~1800 chars is about 450 tokens)
#   CHUNK_OVERLAP_CHARS  characters repeated between neighbouring chunks
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY", "markdown")
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "1800"))
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP_CHARS", "200"))


def read_markdown(markdown_file: str) -> str:
    """
    Read markdown content.

    Args:
        markdown_file: Markdown file path.

    Returns:
        Markdown content.
    """
    return Path(markdown_file).read_text(encoding="utf-8")


def _size_splitter() -> RecursiveCharacterTextSplitter:
    """Markdown-aware splitter: breaks at headings, paragraphs, then table rows/lines."""
    return RecursiveCharacterTextSplitter.from_language(
        Language.MARKDOWN,
        chunk_size=CHUNK_MAX_CHARS,
        chunk_overlap=CHUNK_OVERLAP_CHARS,
    )


def chunk_markdown(
    markdown_file: str,
    embeddings=None,
    strategy: str | None = None
) -> list[Document]:
    """
    Split markdown into chunks.

    Why not only semantic chunking: annual-report markdown is full of tables,
    which have almost no sentence boundaries. The semantic splitter then
    produces a few huge chunks (tens of thousands of characters), so retrieval
    cannot pick out the right part and the LLM prompt becomes enormous. It is
    also slow, because it embeds every sentence while splitting.

    Args:
        markdown_file: Markdown file path.
        embeddings: Only needed for strategy="semantic".
        strategy: "markdown" (default) or "semantic". Falls back to CHUNK_STRATEGY.
            Both strategies guarantee chunks of at most CHUNK_MAX_CHARS.

    Returns:
        List of chunks.
    """
    markdown_content = read_markdown(markdown_file)
    strategy = (strategy or CHUNK_STRATEGY).lower()
    size_splitter = _size_splitter()

    if strategy == "semantic":
        if embeddings is None:
            raise ValueError("strategy='semantic' needs an embeddings object.")

        # Imported here so the default path doesn't depend on langchain-experimental.
        from langchain_experimental.text_splitter import SemanticChunker

        semantic_chunks = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type="percentile"
        ).create_documents([markdown_content])

        # Cap oversized semantic chunks so none is huge
        return size_splitter.split_documents(semantic_chunks)

    if strategy != "markdown":
        raise ValueError(f"Unknown chunk strategy: {strategy!r} (use 'markdown' or 'semantic')")

    return size_splitter.create_documents([markdown_content])


if __name__ == "__main__":
    import sys

    # Make the project root importable when running this file directly.
    project_root = Path(__file__).resolve().parent.parent
    sys.path.append(str(project_root))

    markdown_file = project_root / "data" / "markdown" / "2024_Apple.md"

    chunks = chunk_markdown(markdown_file=str(markdown_file))

    sizes = sorted(len(chunk.page_content) for chunk in chunks)
    print(f"Generated {len(chunks)} chunks | characters per chunk: "
          f"min {sizes[0]:,}, median {sizes[len(sizes) // 2]:,}, max {sizes[-1]:,}\n")

    for index, chunk in enumerate(chunks[:3]):
        print("=" * 80)
        print(f"Chunk {index + 1}")
        print("=" * 80)
        print(chunk.page_content[:1000])
        print()