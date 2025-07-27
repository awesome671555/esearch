import json
from functools import lru_cache
from typing import Any, Dict, Optional

import requests
from app.config import (ES_URL, FILTERS_URL, INDEX_NAME, KNN_K, MODEL_NAME,
                        MODEL_PRETRAINED, NUM_CANDIDATES, REQUEST_TIMEOUT)
from app.embeddings import get_embedder
from app.es_index import get_document, get_es_client
from app.search import parse_facets_json, search_by_image, search_by_text
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

app = FastAPI(title="DAZ Search API", description="Search DAZ catalog using text and images")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")
templates.env.filters["tojson"] = lambda v: Markup(json.dumps(v))


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    embedder = get_embedder()
    return {
        "status": "ok",
        "es_url": ES_URL,
        "index": INDEX_NAME,
        "model": f"{MODEL_NAME}/{MODEL_PRETRAINED}",
        "dims": embedder.dims
    }


@app.get("/filters")
async def get_filters_endpoint():
    """Proxy the Filters JSON from DAZ API."""
    try:
        response = requests.get(FILTERS_URL, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        raise HTTPException(status_code=503, detail=f"Error fetching filters: {str(e)}")


@app.get("/doc/{slab_id}")
async def get_document_endpoint(slab_id: str):
    """Get a document by slab_id."""
    es = get_es_client()
    doc = get_document(es, slab_id)

    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document with slab_id {slab_id} not found")

    return doc


@app.post("/search/text")
async def search_text_endpoint(
        query: Dict[str, Any]
):
    """Search for images using text query."""
    if "query" not in query or not isinstance(query["query"], str):
        raise HTTPException(status_code=400, detail="Query text is required")

    query_text = query["query"]
    k = query.get("k", KNN_K)
    num_candidates = query.get("num_candidates", NUM_CANDIDATES)
    facets = query.get("facets", None)

    try:
        results = search_by_text(
            query_text=query_text,
            k=k,
            num_candidates=num_candidates,
            facets=facets
        )
        return {"hits": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")


@app.post("/search/image")
async def search_image_endpoint(
        file: UploadFile = File(...),
        k: int = Form(KNN_K),
        num_candidates: int = Form(NUM_CANDIDATES),
        facets_json: Optional[str] = Form(None)
):
    """Search for images using an image query."""
    try:
        # Read the image file
        image_data = await file.read()

        # Parse facets if provided
        facets = parse_facets_json(facets_json)

        # Perform the search
        results = search_by_image(
            image_data=image_data,
            k=k,
            num_candidates=num_candidates,
            facets=facets
        )

        return {"hits": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")


FACETS_URL = "https://www.daz3d.com/dazstatic/slab/getFilters?all=true&compress=false"


def _collect(node, out):
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                out.append(k)
            _collect(v, out)
    elif isinstance(node, list):
        for it in node:
            _collect(it, out)


@lru_cache(maxsize=1)
def facet_groups():
    r = requests.get(FACETS_URL, timeout=30, headers={"User-Agent": "curl/7"})
    r.raise_for_status()
    data = r.json()
    if isinstance(data, dict):
        keys = [k for k, v in data.items() if not str(k).startswith("_") and isinstance(v, dict)]
    else:
        keys = []
    return tuple(keys)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    try:
        groups = list(facet_groups())
    except Exception:
        groups = []
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "api_base_json": json.dumps("/"), "facet_groups_json": json.dumps(groups)},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
