import os
import pathlib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# 1. Load env vars
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    raise RuntimeError("GOOGLE_API_KEY not found in .env")

# 2. Configure Gemini API
import google.generativeai as genai
genai.configure(api_key=google_api_key)

# 3. LlamaIndex imports
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.readers.file import PDFReader
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import StorageContext, load_index_from_storage

# 4. FastAPI app
app = FastAPI()

# 5. Paths
BASE_DIR = pathlib.Path(__file__).resolve().parent.parent   # ← changed
UPLOADS_DIR = BASE_DIR / "uploads"   # python-service/uploads
INDEXES_DIR = BASE_DIR / "indexes"   # python-service/indexes
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
INDEXES_DIR.mkdir(parents=True, exist_ok=True)

# 6. Models
llm_model = Gemini(models="gemini-pro", api_key=google_api_key)
embed_model = GeminiEmbedding(model_name="gemini-embedding-001")

class IngestPayload(BaseModel):
    docId: str
    filename: str  # only filename, not path

class QueryPayload(BaseModel):
    docId: str
    question: str

def _index_dir_for(doc_id: str) -> pathlib.Path:
    return INDEXES_DIR / doc_id

# --- API endpoints ---

@app.post("/ingest")
async def ingest(payload: IngestPayload):
    """
    Ingest a PDF from uploads/<filename> and build an index under indexes/<docId>
    """
    pdf_path = UPLOADS_DIR / payload.filename
    if not pdf_path.exists():
        raise HTTPException(status_code=400, detail=f"File not found: {pdf_path}")

    reader = PDFReader()
    documents = reader.load_data(file=pdf_path)

    # Chunking
    Settings.node_parser = SentenceSplitter(chunk_size=800, chunk_overlap=20)

    # Build index
    index = VectorStoreIndex.from_documents(
        documents,
        llm=llm_model,
        embed_model=embed_model,
        chunk_size=800,
        chunk_overlap=20,
    )

    # Persist index
    storage_dir = _index_dir_for(payload.docId)
    storage_dir.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(storage_dir))

    return {"ok": True, "docId": payload.docId}

@app.post("/query")
async def query(payload: QueryPayload):
    """
    Query an existing index by docId
    """
    storage_dir = _index_dir_for(payload.docId)
    if not storage_dir.exists():
        raise HTTPException(status_code=404, detail=f"Index not found for docId {payload.docId}")

    storage_context = StorageContext.from_defaults(persist_dir=str(storage_dir))
    index = load_index_from_storage(
        storage_context,
        embed_model=embed_model,
        llm=llm_model
    )

    query_engine = index.as_query_engine(llm=llm_model)
    result = query_engine.query(payload.question)
    answer_text = getattr(result, "response", str(result))

    return {"answer": answer_text}

@app.get("/health")
async def health():
    return {"status": "ok"}



