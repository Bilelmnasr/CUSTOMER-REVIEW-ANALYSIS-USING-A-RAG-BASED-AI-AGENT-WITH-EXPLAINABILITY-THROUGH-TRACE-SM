from fastapi import FastAPI
from pydantic import BaseModel

from trace_sm_generic import process_post as process_pre_rag
#from trace_sm_fashion import process_post as process_post_rag
from trace_sm_restaurant import process_post as process_post_rag

app = FastAPI(title="TRACE-SM API")

# ------------------------------
# Request schema
# ------------------------------
class TraceRequest(BaseModel):
    post: str
    stage: str  # "pre" or "post"

# ------------------------------
# Unified TRACE-SM endpoint
# ------------------------------
@app.post("/moderate")
def moderate(request: TraceRequest):
    """
    TRACE-SM moderation endpoint.

    stage = "pre"  -> prompt safety before RAG
    stage = "post" -> restaurant insight explainability after RAG
    """
# fashions insight explainability after RAG

    if request.stage == "pre":
        return process_pre_rag(request.post)

    elif request.stage == "post":
        return process_post_rag(request.post)

    else:
        return {
            "error": "Invalid stage. Use 'pre' or 'post'."
        }
