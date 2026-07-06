import os
import zipfile
import io
from typing import Annotated
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import Depends

from app.core.rag import KNOWLEDGE_BASE, refresh_knowledge_base, user_query
from app.core.database import get_db
from app.schemas.schemas import QueryRequest, QueryResponse

router = APIRouter(prefix="/api", tags=["RAG"])


@router.get("/health")
def api_health_status():
    return {"status": "healthy", "message": "Personal Knowledge Base API is running"}


@router.get("/documents")
async def list_documents():
    folder_path = KNOWLEDGE_BASE
    if not os.path.exists(folder_path):
        raise HTTPException(status_code=404, detail="Knowledge base folder not found")
    
    files = os.listdir(folder_path)
    return {
        "uploaded_files": files,
        "count_of_files": len(files)
    }


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_folder(
    file: Annotated[UploadFile, File(...)],
):
    if not file.filename.lower().endswith('.zip'):
        raise HTTPException(status_code=400, detail="Only ZIP files are allowed.")

    upload_dir = KNOWLEDGE_BASE
    os.makedirs(upload_dir, exist_ok=True)

    try:
        content = await file.read()
        extracted_count = 0
        supported_extensions = {".pdf", ".txt", ".md"}

        with zipfile.ZipFile(io.BytesIO(content)) as zip_ref:
            for member in zip_ref.namelist():
                if member.startswith('__MACOSX') or os.path.basename(member).startswith('.'):
                    continue
                if any(member.lower().endswith(ext) for ext in supported_extensions):
                    zip_ref.extract(member, upload_dir)
                    extracted_count += 1

        if extracted_count == 0:
            return {"message": "No supported files found in ZIP.", "extracted_files": 0}

        await refresh_knowledge_base()
        
        return {
            "message": f"Success! {extracted_count} document(s) uploaded and indexed.",
            "extracted_files": extracted_count,
            "zip_filename": file.filename
        }

    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Invalid ZIP file")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.post("/query", response_model=QueryResponse)
async def user_query_for_rag(
    request: QueryRequest, 
    db: AsyncSession = Depends(get_db)
):
    if not request.question:
        raise HTTPException(status_code=400, detail="Question is required")
    
    try:
        result = await user_query(db, request.question)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{filename}")
async def delete_document(filename: str):
    filename = os.path.basename(filename)
    file_path = os.path.join(KNOWLEDGE_BASE, filename)

    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail=f"File '{filename}' not found")

    os.remove(file_path)
    await refresh_knowledge_base()

    return {"success": True, "message": f"Document '{filename}' deleted and index refreshed."}


@router.post("/refresh")
async def refresh_db():
    try:
        await refresh_knowledge_base()
        return {"message": "Knowledge base refreshed successfully!"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Refresh failed: {str(e)}")