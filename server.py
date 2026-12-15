import os
import json
import shutil
from typing import Annotated, List
from typing_extensions import TypedDict
from dotenv import load_dotenv

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["USER_AGENT"] = "DocuMindAI/1.0"
load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFDirectoryLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

app = FastAPI(title="DocuMind AI")

UPLOAD_DIR = "uploaded_pdfs"
INDEX_DIR = "faiss_index"
URLS_FILE = "urls.json"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs("static", exist_ok=True)
if not os.path.exists(URLS_FILE):
    with open(URLS_FILE, "w") as f:
        json.dump([], f)

# 1. Free Local Embeddings & Groq LLM
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

def get_saved_urls() -> List[str]:
    with open(URLS_FILE, "r") as f:
        return json.load(f)

def save_urls(urls: List[str]):
    with open(URLS_FILE, "w") as f:
        json.dump(urls, f, indent=2)

# Load existing FAISS index if present
vectorstore = None
if os.path.exists(INDEX_DIR):
    vectorstore = FAISS.load_local(
        INDEX_DIR, embeddings, allow_dangerous_deserialization=True
    )

def rebuild_index() -> int:
    global vectorstore
    all_docs = []

    # Load all PDFs
    pdf_files = [f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith(".pdf")]
    if pdf_files:
        all_docs.extend(PyPDFDirectoryLoader(UPLOAD_DIR).load())

    # Load all saved Web URLs
    urls = get_saved_urls()
    if urls:
        web_docs = WebBaseLoader(web_paths=urls, continue_on_failure=True).load()
        all_docs.extend(web_docs)

    # If everything was deleted, clear FAISS from memory and disk
    if not all_docs:
        vectorstore = None
        if os.path.exists(INDEX_DIR):
            shutil.rmtree(INDEX_DIR)
        return 0

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=150
    ).split_documents(all_docs)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(INDEX_DIR)
    return len(chunks)

# 2. LangGraph Stateful RAG Workflow
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]
    context: str

def retrieve_node(state: ChatState):
    if vectorstore is None:
        return {"context": "NO_SOURCES_INDEXED"}
    latest_question = state["messages"][-1].content
    docs = vectorstore.as_retriever(search_kwargs={"k": 4}).invoke(latest_question)

    formatted_parts = []
    for d in docs:
        source = d.metadata.get("source", "Unknown")
        if source.startswith("http"):
            label = f"[Web Link: {source}]"
        else:
            page = d.metadata.get("page", 0) + 1
            label = f"[PDF: {os.path.basename(source)} | Page {page}]"
        formatted_parts.append(f"{label}: {d.page_content}")

    return {"context": "\n\n".join(formatted_parts)}

def generate_node(state: ChatState):
    if state["context"] == "NO_SOURCES_INDEXED":
        return {"messages": [llm.invoke("Tell the user politely to upload a PDF or add a website link in the sidebar first.")]}

    sys_prompt = SystemMessage(content=f"""
You are a helpful, accurate customer support AI assistant.
Answer the user's question using ONLY the retrieved context below.
Always cite the exact PDF File Name + Page Number OR the exact Web URL at the end of your answer.
If the answer is not in the context, clearly say you could not find it in the indexed sources.

Retrieved Context:
{state['context']}
""")
    response = llm.invoke([sys_prompt] + state["messages"])
    return {"messages": [response]}

builder = StateGraph(ChatState)
builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate_node)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

rag_graph = builder.compile(checkpointer=MemorySaver())

# 3. API Endpoints
class ChatRequest(BaseModel):
    message: str
    session_id: str

class UrlRequest(BaseModel):
    url: str

@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")

@app.get("/sources")
def list_sources():
    pdfs = [f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith(".pdf")]
    urls = get_saved_urls()
    return {"pdfs": pdfs, "urls": urls}

@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

    total_chunks = rebuild_index()
    return {"message": f"Indexed {len(files)} PDF(s). Total chunks: {total_chunks}"}

@app.delete("/pdfs/{filename}")
def delete_pdf(filename: str):
    # Prevent path traversal attacks
    safe_name = os.path.basename(filename)
    file_path = os.path.join(UPLOAD_DIR, safe_name)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="PDF not found.")
    os.remove(file_path)
    total_chunks = rebuild_index()
    return {"message": f"Deleted '{safe_name}'. Remaining chunks: {total_chunks}"}

@app.post("/urls")
def add_url(req: UrlRequest):
    clean_url = req.url.strip()
    if not clean_url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")

    urls = get_saved_urls()
    if clean_url in urls:
        raise HTTPException(status_code=400, detail="This URL is already indexed.")

    urls.append(clean_url)
    save_urls(urls)
    total_chunks = rebuild_index()
    return {"message": f"Added URL. Total chunks: {total_chunks}"}

@app.delete("/urls")
def delete_url(req: UrlRequest):
    urls = get_saved_urls()
    if req.url not in urls:
        raise HTTPException(status_code=404, detail="URL not found.")
    urls.remove(req.url)
    save_urls(urls)
    total_chunks = rebuild_index()
    return {"message": f"Removed URL. Remaining chunks: {total_chunks}"}

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    config = {"configurable": {"thread_id": req.session_id}}
    result = rag_graph.invoke(
        {"messages": [HumanMessage(content=req.message)]},
        config=config
    )
    return {"reply": result["messages"][-1].content}