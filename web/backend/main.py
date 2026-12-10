"""FastAPI app. Run from the Project folder:  python -m uvicorn web.backend.main:app --port 8000"""
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data_hub import IMAGE_VECTORS, ensure_data
from rag.generation.llm import MODEL_NAME as RAG_MODEL
from ranking.ranking_pipeline import SearchEngine

from web.backend.api.routes import chat, image_search, movies, text_search
from web.backend.schemas import Health
from web.backend.services.movie_service import load_plots


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_data()                      # download missing data/indexes from Hugging Face
    app.state.engine = SearchEngine()
    app.state.rag = None               # loaded on the first question (services/chat_service.py)
    app.state.rag_lock = threading.Lock()
    app.state.image_index = IMAGE_VECTORS
    app.state.plots = load_plots()
    yield


app = FastAPI(title='Movie Search API', lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'],
    allow_methods=['*'],
    allow_headers=['*'],
)

app.include_router(text_search.router)
app.include_router(image_search.router)
app.include_router(chat.router)
app.include_router(movies.router)


@app.get('/health', response_model=Health)
def health(request: Request):
    state = request.app.state
    return Health(
        search_ready=getattr(state, 'engine', None) is not None,
        image_search_ready=IMAGE_VECTORS.exists(),
        rag_loaded=getattr(state, 'rag', None) is not None,
        rag_model=RAG_MODEL,
    )
