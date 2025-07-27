import json
from typing import Any, Dict, List, Optional

from app.config import ES_URL, INDEX_NAME
from app.embeddings import get_embedder
from elasticsearch import Elasticsearch, helpers
from elasticsearch.exceptions import NotFoundError


def get_es_client() -> Elasticsearch:
    """Get Elasticsearch client."""
    return Elasticsearch(ES_URL)

def get_index_mapping() -> Dict[str, Any]:
    """Get the Elasticsearch index mapping."""
    embedder = get_embedder()
    dims = embedder.dims
    
    return {
        "mappings": {
            "properties": {
                "id": {"type": "keyword"},
                "slab_id": {"type": "keyword"},
                "parent_slab_id": {"type": "keyword"},
                "image_urls": {"type": "keyword"},
                "search_text": {"type": "text"},
                "facets": {
                    "type": "object",
                    "dynamic": "true",
                    "properties": {}
                },
                "image_vector": {
                    "type": "dense_vector",
                    "dims": dims,
                    "index": True,
                    "similarity": "cosine"
                },
                "text_vector": {
                    "type": "dense_vector",
                    "dims": dims,
                    "index": True,
                    "similarity": "cosine"
                },
                "raw": {
                    "type": "object",
                    "enabled": False
                }
            },
            "dynamic_templates": [
                {
                    "facets_as_keywords": {
                        "path_match": "facets.*",
                        "mapping": {
                            "type": "keyword"
                        }
                    }
                }
            ]
        }
    }

def create_index(es: Optional[Elasticsearch] = None, recreate: bool = False) -> None:
    """Create the Elasticsearch index with the appropriate mapping."""
    if es is None:
        es = get_es_client()
    
    if recreate:
        try:
            es.indices.delete(index=INDEX_NAME)
            print(f"Deleted existing index: {INDEX_NAME}")
        except NotFoundError:
            pass
    
    # Check if index exists
    if not es.indices.exists(index=INDEX_NAME):
        mapping = get_index_mapping()
        es.indices.create(index=INDEX_NAME, body=mapping)
        print(f"Created index: {INDEX_NAME}")
    else:
        print(f"Index {INDEX_NAME} already exists")

def index_document(es: Elasticsearch, doc: Dict[str, Any]) -> None:
    """Index a single document."""
    es.index(index=INDEX_NAME, id=doc["id"], document=doc)

def bulk_index_documents(es: Elasticsearch, docs: List[Dict[str, Any]]) -> None:
    """Bulk index multiple documents."""
    actions = [
        {
            "_index": INDEX_NAME,
            "_id": doc["id"],
            "_source": doc
        }
        for doc in docs
    ]
    
    success, failed = helpers.bulk(
        es, 
        actions, 
        stats_only=True, 
        raise_on_error=False,
        chunk_size=100
    )
    
    print(f"Indexed {success} documents, {failed} failed")
    
    if failed > 0:
        print("Some documents failed to index. Check Elasticsearch logs for details.")

def get_document(es: Elasticsearch, slab_id: str) -> Optional[Dict[str, Any]]:
    """Get a document by slab_id."""
    doc_id = f"slab-{slab_id}"
    try:
        result = es.get(index=INDEX_NAME, id=doc_id)
        return result["_source"]
    except NotFoundError:
        return None