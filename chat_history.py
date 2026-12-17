from langchain_community.chat_message_histories import RedisChatMessageHistory

REDIS_URL= "redis://localhost:6379/0"

def get_session_history(session_id:str):

    chat_history=RedisChatMessageHistory(
        session_id= session_id,
        url=REDIS_URL,
    )

    return chat_history