from contextlib import  asynccontextmanager
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from rag_pipeline import  create_rag_chain
from chat_history import get_session_history
from query_router import route_query, init_router
from chat_llm import llm
from starlette.middleware.sessions import SessionMiddleware  #request.session requires Starlette's SessionMiddleware BECAUSE session.request doesnot exist on default FastAPI request.
from auth import router as auth_router
import os

BASE_DIR= Path(__file__).resolve().parent

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepare resources that are shared by all chat requests.

    This runs when the application starts. The RAG chain is saved on app.state
    so each request can reuse it instead of rebuilding the whole pipeline.
    """
    rag_chain= create_rag_chain()
    app.state.rag_chain= rag_chain  #app.state let us store application level objects that can be  accessed by incoming requests.
    yield


app= FastAPI(lifespan=lifespan)
app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("SESSION_SECRET"),
    same_site="lax",  #protect against CSRF
    https_only=False, #Local Development Only.
)

app.include_router(auth_router)

init_router(llm) # The router is initialized once with the chat LLM and reused for every request.



@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(BASE_DIR/"static"/"index.html")

class ChatRequest(BaseModel):
    question: str


@app.post("/chat")
def chat(request:ChatRequest,  req: Request):
    """Receive a chat request and decide whether it is handled locally or by RAG.
    The steps are: load this session's history, run the router, return a fixed
    greeting/refusal when routing stops the request, or send the rewritten
    question and matching categories to the RAG pipeline.
    """
    user= req.session.get("user")
    if not user or not user.get("google_id"):
        raise HTTPException(
            status_code=401,
            detail="Please Login To Access The Chatbot"
        )

    session_id=user["google_id"]

    #Retrieve existing conversation history from Redis.
    chat_history=get_session_history(
        session_id
    ).messages

    # Checking whether the question is allowed.
    routing_result=route_query(
        request.question,
        chat_history
    )

    #handling gretings and rejected questions locally.
    if routing_result["handled"]:
        return {
            "session_id":session_id,
            "question": request.question,
            "answer": routing_result["response"]
        }

    #only allowed question reaching the RAG pipleine.
    rag_chain= req.app.state.rag_chain
    response= rag_chain.invoke({"question":routing_result["question"],
                                "categories": routing_result["categories"]},
                               config={
                                   "configurable":{
                                       "session_id": session_id
                                   }
                               }
                               ) 

    return {
        "session_id":session_id,
        "question":request.question,
        "answer": response
    }