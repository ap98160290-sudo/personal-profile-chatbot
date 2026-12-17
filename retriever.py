from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


BASE_DIR = Path(__file__).resolve().parent
CHROMA_DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "personal_knowledge_v2"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RETRIEVAL_K = 5


# --------------------------------------------------------------------------- #
# Initialize embedding model and vector store once
# --------------------------------------------------------------------------- #

embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME
)

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embedding_model,
    persist_directory=str(CHROMA_DB_DIR),
)


# --------------------------------------------------------------------------- #
# Retrieve documents using optional category filters
# --------------------------------------------------------------------------- #

def retrieve_documents(
    question: str,
    categories: list[str] | None = None,
):
    """Search the knowledge base and optionally limit the search to categories.

    One category creates a filter for that exact category. Several categories
    create a filter that accepts any of those categories. When no category is
    supplied, Chroma searches the whole knowledge base.
    """
    search_filter = None

    if categories:
        if len(categories) == 1:
            search_filter = {
                "category": categories[0]
            }
        else:
            search_filter = {
                "category": {
                    "$in": categories
                }
            }

    documents = vector_store.similarity_search(
        query=question,
        k=RETRIEVAL_K,
        filter=search_filter,
    )

    return documents


