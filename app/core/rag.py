from datetime import datetime
import hashlib
import json
import os
from langchain_core.documents import Document
from typing import Any, Dict, List, Tuple
from uuid import UUID
from dotenv import load_dotenv
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
# from langchain_chroma import Chroma
from langchain_core.output_parsers import PydanticOutputParser
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_postgres import PGVector
from app.core.crud import get_messages_by_conversation
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from sqlalchemy.ext.asyncio import AsyncSession
from app.schemas.schemas import DocumentMetadata
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker, LLMChainExtractor
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

load_dotenv()

# BM25_INDEX_PATH = "./bm25_index.pkl"
KNOWLEDGE_BASE = "./knowledge_base"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "knowledge_base"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

METADATA_CACHE_DIR = "./metadata_cache"
os.makedirs(METADATA_CACHE_DIR, exist_ok=True)

# llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1, api_key=GROQ_API_KEY)
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.1, api_key=GROQ_API_KEY)

vectorstore = None
rag_chain = None
bm25_retriever = None
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
CONNECTION_STRING = os.getenv("DATABASE_URL")

metadata_parser = PydanticOutputParser(pydantic_object=DocumentMetadata)


def document_hash(doc) -> str:
    content = doc.page_content.strip()
    source = doc.metadata.get("source", "").strip()
    combined = f"{source}\n{content}"
    return hashlib.sha256(
        combined.encode("utf-8")
    ).hexdigest()


def save_metadata_cache(doc_hash: str, metadata: dict):
    path = os.path.join(METADATA_CACHE_DIR, f"{doc_hash}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def load_metadata_cache(doc_hash: str) -> dict | None:
    path = os.path.join(METADATA_CACHE_DIR, f"{doc_hash}.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return None
    return None


async def extract_metadata(doc) -> Tuple[dict, float]:
    prompt = ChatPromptTemplate.from_template(
        """
        You are an expert document indexing assistant. Extract metadata to improve semantic retrieval.

        Filename: {filename}
        Content (first 5000 chars):
        {content}

        {format_instructions}

        Rules:
        - Prefer broad, useful tags
        - Only use information present in the document
        - Lower confidence if uncertain
        Return only valid JSON.
        """
    )

    filename = os.path.basename(doc.metadata.get("source", "Unknown"))

    try:
        response = await llm.ainvoke(
            prompt.format(
                filename=filename,
                content=doc.page_content[:5000],
                format_instructions=metadata_parser.get_format_instructions()
            )
        )
        parsed = metadata_parser.parse(response.content)
        metadata_dict = parsed.dict()
        metadata_dict["extracted_at"] = datetime.now().isoformat()
        confidence = metadata_dict.get("confidence", 0.65)

        final_metadata = {**doc.metadata, **metadata_dict}
        return final_metadata, confidence

    except Exception as e:
        print(f"Metadata extraction failed: {e}")
        fallback = {
            **doc.metadata, 
            "title": filename, 
            "summary": "Failed", 
            "document_type": "Other",
            "tags": ["unknown"], 
            "importance": 3, 
            "confidence": 0.3, 
            "extracted_at": datetime.now().isoformat()}
        return fallback, 0.3


async def load_documents(folder_path: str = KNOWLEDGE_BASE) -> List:
    """Load raw pages"""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
        return []

    documents = []
    for loader in [
        DirectoryLoader(folder_path, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True),
        DirectoryLoader(folder_path, glob="**/*.txt", loader_cls=TextLoader, show_progress=True),
        DirectoryLoader(folder_path, glob="**/*.md", loader_cls=TextLoader, show_progress=True),
    ]:
        try:
            docs = loader.load()
            documents.extend(docs)
        except Exception as e:
            print(f"Error loading {loader}: {e}")
    return documents


def merge_pages_by_source(docs: List) -> List:
    """Group pages by source file and merge them into single documents"""
    from collections import defaultdict
    grouped = defaultdict(list)

    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        grouped[source].append(doc)

    merged_docs = []
    for source, pages in grouped.items():
        full_content = "\n\n".join(page.page_content for page in pages)
        
        merged_metadata = pages[0].metadata.copy()
        merged_metadata["page_count"] = len(pages)
        merged_metadata["original_pages"] = len(pages)

        merged_doc = Document(
            page_content=full_content,
            metadata=merged_metadata
        )
        merged_docs.append(merged_doc)
        print(f"Merged {len(pages)} pages → 1 document: {os.path.basename(source)}")

    return merged_docs


async def load_documents_with_metadata(folder_path: str = KNOWLEDGE_BASE) -> List:
    """Main improved ingestion function"""
    raw_pages = await load_documents(folder_path)
    print(f"Loaded {len(raw_pages)} pages total")

    merged_docs = merge_pages_by_source(raw_pages)
    print(f"After merging: {len(merged_docs)} documents")

    enriched_docs = []
    for doc in merged_docs:
        doc_hash = document_hash(doc)
        cached = load_metadata_cache(doc_hash)

        if cached:
            doc.metadata = cached
            print(f"✓ Cache hit: {os.path.basename(doc.metadata.get('source',''))}")
        else:
            metadata, conf = await extract_metadata(doc)
            doc.metadata = metadata
            save_metadata_cache(doc_hash, metadata)
            print(f"→ Metadata extracted (conf: {conf:.2f})")

        enriched_docs.append(doc)

    return enriched_docs


async def get_vectorstore():
    global vectorstore

    print("Before:", vectorstore)

    if vectorstore is None:
        vectorstore = PGVector(
            embeddings=embeddings,
            collection_name=COLLECTION_NAME,
            connection=CONNECTION_STRING,
            use_jsonb=True,
            async_mode=True,
            create_extension=False,
        )

        print("Created:", vectorstore)
        print("Type:", type(vectorstore))

    print("Returning:", vectorstore)
    return vectorstore


async def vector_store(docs: List):
    if not docs:
        return None

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
    )
    texts = text_splitter.split_documents(docs)

    vectorstore = await get_vectorstore()
    print("Received:", vectorstore)
    print("Type:", type(vectorstore))
    await vectorstore.aadd_documents(texts)
    print(f"✅ Added {len(texts)} chunks to PGVector")
    return vectorstore


cross_encoder = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
reranker = CrossEncoderReranker(model=cross_encoder, top_n=2)


async def get_hybrid_retriever(vectorstore, docs=None, filters: dict = None):
    global bm25_retriever
    
    vector_retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": 4,
            "filter": filters,
        }
    )

    if bm25_retriever is None and docs:
        bm25_retriever = BM25Retriever.from_documents(docs)
        bm25_retriever.k = 4

    ensemble = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.4, 0.6]
    )

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=ensemble
    )
    return compression_retriever


async def init_bm25_retriever(docs: List):
    global bm25_retriever
    if docs:
        bm25_retriever = BM25Retriever.from_documents(docs)
        bm25_retriever.k = 6


async def create_rag_chain(retriever):
    # Optional: Add LLM-based context compressor
    compressor = LLMChainExtractor.from_llm(llm)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=retriever
    )

    system_prompt = """
    You are an intelligent Second Brain assistant.

    Previous Conversation:
    {chat_history}

    Context:
    {context}

    Question: {input}

    Answer concisely using only the context above. 
    If you cannot answer, say so clearly.
    """

    prompt = ChatPromptTemplate.from_template(system_prompt)

    qa_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(compression_retriever, qa_chain)
    return rag_chain


async def ini_rag():
    global rag_chain
    docs = await load_documents_with_metadata()

    if docs:
        await vector_store(docs)
        retriever = await get_hybrid_retriever(vectorstore, docs)
        rag_chain = await create_rag_chain(retriever)
        print("✅ RAG initialized with reranker + metadata filtering support")
    else:
        print("No documents found")


async def refresh_knowledge_base():
    global vectorstore, rag_chain, bm25_retriever
    vectorstore = None
    rag_chain = None
    bm25_retriever = None
    await ini_rag()


async def user_query(db: AsyncSession, question: str, conversation_id: UUID = None, filters: dict = None) -> Dict[str, Any]:
    global rag_chain
    if not rag_chain:
        await ini_rag()

    chat_history = ""
    if conversation_id:
        messages = (await get_messages_by_conversation(db, conversation_id))[-4:]

        chat_history = "\n".join(
            f"{'User' if m.role == 'user' else 'Assistant'}: {m.content}"
            for m in messages
        )

    try:
        response = await rag_chain.ainvoke({
            "input": question,
            "chat_history": chat_history
        })

        answer = response.get("answer", "")
        context = response.get("context", [])

        sources = []
        seen = set()
        for doc in context[:5]:
            source = doc.metadata.get("source", "Unknown")
            key = (source, doc.metadata.get("page"))
            if key not in seen:
                seen.add(key)
                sources.append({
                    "title": doc.metadata.get("title"),
                    "source": source,
                    "page": doc.metadata.get("page"),
                    "confidence": doc.metadata.get("confidence")
                })

        return {"answer": answer, "sources": sources}

    except Exception as e:
        return {"answer": f"Error: {str(e)}", "sources": []}