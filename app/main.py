from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api import conv_endpoints, rag_endpoints

app = FastAPI(
    title="Personal Knowledge Base - Second Brain",
    description="Your AI-powered personal RAG assistant",
    version="1.0.0"
)

app.include_router(conv_endpoints.router)
app.include_router(rag_endpoints.router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    print("🚀 Starting Personal Knowledge Base API...")


@app.get("/")
async def root():
    return {
        "message": "Welcome to Your Personal Second Brain API!",
        "docs": "/docs",
        "health": "/api/health"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)