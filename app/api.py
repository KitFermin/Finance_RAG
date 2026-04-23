"""FastAPI REST API — 14 эндпоинтов с Swagger. Запуск: uvicorn app.api:app --reload --port 8000"""

import os, shutil
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.config import settings
from app.pdf_loader import load_and_split_pdf
from app import store, rag, analyzer, nlp
from app.feedback import save_rating, get_stats
from app import graph_rag

app = FastAPI(title="Financial Document Analyzer", version="3.0.0", description="RAG + Graph RAG для анализа финансовых документов")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class QueryReq(BaseModel):
    question: str
    collection: str
class ColReq(BaseModel):
    collection: str
class CompareReq(BaseModel):
    collection_1: str
    collection_2: str
class RatingReq(BaseModel):
    question: str
    answer: str
    rating: int
    collection: str

@app.get("/api/health", tags=["System"])
def health():
    return {"status": "ok", "model": settings.llm_model}

@app.post("/api/upload", tags=["Documents"])
async def upload(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Только PDF")
    os.makedirs(settings.upload_dir, exist_ok=True)
    path = os.path.join(settings.upload_dir, file.filename)
    with open(path, "wb") as f: shutil.copyfileobj(file.file, f)
    chunks = load_and_split_pdf(path)
    n = store.index_documents(chunks, file.filename)
    return {"status": "ok", "filename": file.filename, "chunks": n}

@app.get("/api/documents", tags=["Documents"])
def documents():
    return [{"name": c, "chunks": store.collection_count(c)} for c in store.list_collections()]

@app.delete("/api/documents/{name}", tags=["Documents"])
def delete_doc(name: str):
    store.delete_collection(name); return {"status": "deleted"}

@app.post("/api/query", tags=["RAG"])
def query(r: QueryReq):
    return rag.ask(r.question, r.collection)

@app.post("/api/query/graph", tags=["Graph RAG"])
def query_graph(r: QueryReq):
    return graph_rag.ask(r.question, r.collection)

@app.post("/api/graph/build", tags=["Graph RAG"])
def build_graph(r: ColReq):
    kg = graph_rag.build_graph(r.collection)
    return kg.get_stats()

@app.post("/api/analyze", tags=["Analysis"])
def analyze(r: ColReq):
    return {"summary": analyzer.summary(r.collection), "kpi": analyzer.extract_kpi(r.collection),
            "risks": analyzer.risks(r.collection), "conclusions": analyzer.conclusions(r.collection)}

@app.post("/api/ner", tags=["NLP"])
def ner(r: ColReq):
    return nlp.extract_entities_from_collection(r.collection)

@app.post("/api/sentiment", tags=["NLP"])
def sentiment(r: ColReq):
    return nlp.analyze_sentiment(r.collection)

@app.post("/api/rate", tags=["Feedback"])
def rate(r: RatingReq):
    save_rating(r.question, r.answer, r.rating, r.collection); return {"status": "saved"}

@app.get("/api/feedback/stats", tags=["Feedback"])
def feedback_stats():
    return get_stats()
