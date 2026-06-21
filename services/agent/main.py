import tempfile
from fastapi import FastAPI, UploadFile
from pydantic import BaseModel

from agent.pipeline import SkinDiseaseAgentPipeline

app = FastAPI()
pipeline = SkinDiseaseAgentPipeline()

class ReviewDecision(BaseModel):
    action: str 
    disease: str | None = None

@app.post("/analyze")
async def analyze(file: UploadFile):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    result, thread_id = pipeline.run(tmp_path)

    if "__interrupt__" in result:
        return {
            "status": "needs_review",
            "thread_id": thread_id,
            "payload": result["__interrupt__"][0].value,
        }

    return {
        "status": "done",
        "disease": result["disease"],
        "confidence": result["confidence"],
        "recommendation": result["recommendation"],
    }

@app.post("/review/{thread_id}")
async def review(thread_id: str, decision: ReviewDecision):
    result = pipeline.resume(thread_id, decision.model_dump())
    return {
        "status": "done",
        "disease": result["disease"],
        "recommendation": result["recommendation"],
    }

@app.get("/health")
async def health():
    return {"status": "ok"}