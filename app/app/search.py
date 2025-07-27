import json
from typing import Any, Dict, List, Optional, Union

from app.config import INDEX_NAME, KNN_K, NUM_CANDIDATES
from app.embeddings import get_embedder
from app.es_index import get_es_client
from elasticsearch import Elasticsearch


def build_knn_query(
        vector: List[float],
        k: int = KNN_K,
        num_candidates: int = NUM_CANDIDATES,
        facets: Optional[Dict[str, Union[str, List[str]]]] = None,
        vector_field: str = "image_vector",
) -> Dict[str, Any]:
    knn: Dict[str, Any] = {
        "field": vector_field,
        "query_vector": vector,
        "num_candidates": num_candidates,
    }

    if facets:
        filter_clauses: List[Dict[str, Any]] = []
        for facet_name, facet_values in facets.items():
            facet_field = f"facets.{facet_name}"
            if isinstance(facet_values, str):
                filter_clauses.append({"term": {facet_field: facet_values}})
            elif isinstance(facet_values, list) and facet_values:
                filter_clauses.append({"terms": {facet_field: facet_values}})
        if filter_clauses:
            knn["filter"] = {"bool": {"filter": filter_clauses}}

    return {"query": {"knn": knn}, "size": k}


TEXT_FIELD = "search_text"
VECTOR_FIELD = "image_vector"
RRF_CONST = 60

def _facet_filters(facets: Optional[Dict[str, Union[str, List[str]]]]) -> List[dict]:
    if not facets:
        return []
    out: List[dict] = []
    for k, v in facets.items():
        if v is None:
            continue
        vals = v if isinstance(v, list) else [v]
        vals = [str(x) for x in vals if str(x).strip()]
        if vals:
            out.append({"terms": {f"facets.{k}.keyword": vals}})
    return out

def _simplify_hits(hits: List[dict]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for h in hits or []:
        s = h.get("_source", {})
        out.append({
            "slab_id": s.get("slab_id"),
            "parent_slab_id": s.get("parent_slab_id"),
            "image_urls": s.get("image_urls", []),
            "facets": s.get("facets", {}),
            "search_text": s.get("search_text", ""),
            "_score": float(h.get("_score") or 0.0),
        })
    return out

def _rrf_merge(knn_hits: List[dict], bm25_hits: List[dict], topk: int, k_rrf: int = RRF_CONST) -> List[dict]:
    ranks: Dict[str, dict] = {}
    def add(lst: List[dict]):
        for i, h in enumerate(lst or []):
            src = h.get("_source", {})
            doc_id = str(src.get("slab_id") or h.get("_id") or "")
            if not doc_id:
                continue
            ent = ranks.setdefault(doc_id, {"hit": h, "rrf": 0.0})
            ent["rrf"] += 1.0 / (k_rrf + i + 1)
    add(knn_hits)
    add(bm25_hits)
    merged = sorted(ranks.values(), key=lambda x: x["rrf"], reverse=True)[:topk]
    return [m["hit"] for m in merged]

def search_by_text(
        query_text: str,
        k: int = KNN_K,
        num_candidates: int = NUM_CANDIDATES,
        facets: Optional[Dict[str, Union[str, List[str]]]] = None,
        es: Optional[Elasticsearch] = None,
        mode: str = "hybrid"  # "clip" | "bm25" | "hybrid" (default)
) -> List[Dict[str, Any]]:
    if es is None:
        es = get_es_client()

    filters = _facet_filters(facets)

    if mode == "bm25":
        body = {
            "size": k,
            "query": {
                "bool": {
                    "must": {"match": {TEXT_FIELD: {"query": query_text, "operator": "and"}}},
                    **({"filter": filters} if filters else {})
                }
            }
        }
        res = es.search(index=INDEX_NAME, body=body,
                        _source=["slab_id","parent_slab_id","image_urls","facets","search_text"])
        return _simplify_hits(res.get("hits", {}).get("hits", []))

    if mode == "clip":
        embedder = get_embedder()
        vec = embedder.embed_text(query_text).tolist()
        knn = {
            "field": VECTOR_FIELD,
            "query_vector": vec,
            "k": k,
            "num_candidates": num_candidates
        }
        if filters:
            knn["filter"] = {"bool": {"filter": filters}}
        body = {"size": k, "knn": knn}
        res = es.search(index=INDEX_NAME, body=body,
                        _source=["slab_id","parent_slab_id","image_urls","facets","search_text"])
        return _simplify_hits(res.get("hits", {}).get("hits", []))

    # hybrid (client-side RRF)
    embedder = get_embedder()
    vec = embedder.embed_text(query_text).tolist()

    knn = {
        "field": VECTOR_FIELD,
        "query_vector": vec,
        "k": max(k, min(num_candidates, 1000)),
        "num_candidates": num_candidates
    }
    if filters:
        knn["filter"] = {"bool": {"filter": filters}}

    knn_res = es.search(
        index=INDEX_NAME,
        body={"size": max(k, 50), "knn": knn},
        _source=["slab_id","parent_slab_id","image_urls","facets","search_text"]
    )
    bm25_res = es.search(
        index=INDEX_NAME,
        body={
            "size": max(k, 50),
            "query": {
                "bool": {
                    "must": {"match": {TEXT_FIELD: {"query": query_text, "operator": "and"}}},
                    **({"filter": filters} if filters else {})
                }
            }
        },
        _source=["slab_id","parent_slab_id","image_urls","facets","search_text"]
    )

    merged_hits = _rrf_merge(
        knn_hits=knn_res.get("hits", {}).get("hits", []),
        bm25_hits=bm25_res.get("hits", {}).get("hits", []),
        topk=k
    )
    return _simplify_hits(merged_hits)

def search_by_image(
        image_data: bytes,
        k: int = KNN_K,
        num_candidates: int = NUM_CANDIDATES,
        facets: Optional[Dict[str, Union[str, List[str]]]] = None,
        es: Optional[Elasticsearch] = None
) -> List[Dict[str, Any]]:
    """Search for images using an image query."""
    if es is None:
        es = get_es_client()

    # Get embedder and embed the query image
    embedder = get_embedder()
    image_vector = embedder.embed_image(image_data).tolist()

    # Build the query
    query_body = build_knn_query(
        vector=image_vector,
        k=k,
        num_candidates=num_candidates,
        facets=facets,
        vector_field="image_vector"  # Image query searches for images
    )

    # Execute the search
    response = es.search(
        index=INDEX_NAME,
        body=query_body,
        _source=["slab_id", "parent_slab_id", "image_urls", "facets", "search_text"]
    )

    # Process and return results
    hits = []
    for hit in response["hits"]["hits"]:
        result = hit["_source"]
        result["_score"] = hit["_score"]
        hits.append(result)

    return hits


def parse_facets_json(facets_json: Optional[str]) -> Optional[Dict[str, Union[str, List[str]]]]:
    """Parse facets JSON string into a dictionary."""
    if not facets_json:
        return None

    try:
        facets = json.loads(facets_json)
        if not isinstance(facets, dict):
            return None
        return facets
    except json.JSONDecodeError:
        return None
