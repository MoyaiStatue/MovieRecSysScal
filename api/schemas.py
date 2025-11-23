from pydantic import BaseModel

class TextRequest(BaseModel):
    text: str
    top_k: int = 10

class UserRequest(BaseModel):
    user_id: int
    top_k: int = 10
