import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ranking.pipeline import SearchEngine
from rag.answer import MODEL_NAME as RAG_MODEL

from web.backend.routes import ask, image, search
from web.backend.schemas import Health

IMAGE_INDEX = ROOT / 'indexes' / 'image_vectors.npy'


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = SearchEngine()
    app.state.rag = None
    app.state.rag_lock = threading.Lock()
    app.state.image_index = IMAGE_INDEX
    app.state.plots = pd.read_csv(ROOT / 'data' / 'processed' / 'movies.csv',
                                  usecols=['movie_id', 'plot']).set_index('movie_id')['plot']
    yield


app = FastAPI(title='Movie Search API', lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'],
    allow_methods=['*'],
    allow_headers=['*'],
)

app.include_router(search.router)
app.include_router(image.router)
app.include_router(ask.router)


@app.get('/health', response_model=Health)
def health(request: Request):
    state = request.app.state
    return Health(
        search_ready=getattr(state, 'engine', None) is not None,
        image_search_ready=IMAGE_INDEX.exists(),
        rag_loaded=getattr(state, 'rag', None) is not None,
        rag_model=RAG_MODEL,
    )
