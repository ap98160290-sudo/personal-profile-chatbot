
from operator import itemgetter

from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
)
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser

from prompt_template.template import chat_prompt
from chat_llm import llm
from chat_history import get_session_history
from retriever import retrieve_documents


def format_docs(documents):
    """Print and join the documents that the retriever selected.

    The printed metadata and text help confirm that the correct knowledge-base
    sections were used. The joined text becomes the context in the final prompt.
    """
    

    return "\n\n".join(
        document.page_content for document in documents
    )


def debug_inputs(inputs):
    """Print the values that are about to enter the answer prompt.

    This is a development helper for checking the final question, retrieved
    context, and chat history together before the answer LLM runs.
    """
   
    return inputs


def create_rag_chain():
    """Build the complete pipeline that retrieves context and creates an answer.

    The pipeline:
    1. Searches the knowledge base using the routed question and categories.
    2. Converts the retrieved documents into readable context text.
    3. Keeps the standalone question and session chat history.
    4. Sends all of that to the answer LLM.
    5. Returns the LLM result as plain text.

    RunnableWithMessageHistory connects the pipeline to the correct Redis
    conversation by using the session_id from the request.
    """

    rag_chain = RunnableParallel({
        "context": RunnableLambda(
            lambda inputs: retrieve_documents(
                question=inputs["question"],
                categories=inputs.get("categories"),
            )
        ) | RunnableLambda(format_docs),

        "question": RunnableLambda(itemgetter("question")),

        "chat_history": RunnableLambda(
            lambda inputs: inputs["chat_history"]
        ),
    }) | RunnableLambda(debug_inputs) | chat_prompt | llm | StrOutputParser()

    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
    )

    return conversational_rag_chain
