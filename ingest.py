from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


BASE_DIR=Path(__file__).resolve().parent
KNOWLEDGE_BASE_DIR=BASE_DIR/"knowledge_base"

def ingest_documents():
    loader=DirectoryLoader(
        path=str(KNOWLEDGE_BASE_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding":"utf-8"},
        show_progress=True,
    )

    documents=loader.load()


    text_splitter= RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks= text_splitter.split_documents(documents)

    for chunk in chunks:
        source = Path(chunk.metadata["source"]).stem

        # Remove the numeric prefix (e.g. 04_)
        category = source.split("_", 1)[1]

        chunk.metadata["category"] = category

    from collections import Counter

    print("\n--- LOADED DOCUMENTS ---")
    for document in documents:
        print(document.metadata.get("source"))

    print("\nTotal documents:", len(documents))

    print("\n--- CHUNKS PER DOCUMENT ---")
    chunk_counts = Counter(
        Path(chunk.metadata["source"]).name
        for chunk in chunks
    )

    for filename, count in chunk_counts.items():
        print(f"{filename}: {count} chunks")

    print("\nTotal chunks:", len(chunks))


    #initialize embedding model.
    embedding_model=HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2'
    )

    CHROMA_DB_DIR = BASE_DIR / "chroma_db"

    vector_store = Chroma(
        collection_name="personal_knowledge_v2",
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_DB_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    chunk_ids=[f"chunk_{i}" for i in range(len(chunks))]

    vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids
    )    

    print("\nDocuments Sucessfully stored in Chroma DB !")
    print("Total Records:", vector_store._collection.count())


if __name__ == "__main__":
    ingest_documents()

