from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from api.schemas import TextRequest, UserRequest
from api.recommender import (
    recommend_for_text,
    recommend_for_user
)

# ---------------------------------------------------
# Initialize FastAPI
# ---------------------------------------------------
app = FastAPI(title="Movie Recommender API")

# ---------------------------------------------------
# Mount frontend (HTML, CSS, JS)
# ---------------------------------------------------
app.mount("/static", StaticFiles(directory="frontend/static"), name="static")
templates = Jinja2Templates(directory="frontend/templates")


# ---------------------------------------------------
# Web UI route
# ---------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def homepage(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ---------------------------------------------------
# API ROUTES
# ---------------------------------------------------
@app.post("/recommend/text")
def recommend_text(request: TextRequest):
    results = recommend_for_text(
        text=request.text,
        top_k=request.top_k
    )
    return {"results": results}


@app.post("/recommend/user")
def recommend_user(request: UserRequest):
    results = recommend_for_user(
        user_id=request.user_id,
        top_k=request.top_k
    )
    return {"results": results}