#!/usr/bin/env python
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set

import requests

WORKERS = 12
BATCH_SIZE = 100

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../app')))

from app.config import (MAX_IMAGES_PER_SLAB, MAX_TEXT_LENGTH, REQUEST_TIMEOUT,
                        SLAB_URL_TEMPLATE)
from app.embeddings import get_embedder
from app.es_index import bulk_index_documents, create_index, get_es_client
from app.facets import (discover_child_slabs, discover_slab_ids,
                        extract_daz_image_url, extract_facet_groups,
                        extract_facets_from_slab, extract_image_bytes,
                        extract_search_text, get_filters)


def fetch_slab(slab_id: int) -> Optional[Dict[str, Any]]:
    url = SLAB_URL_TEMPLATE.format(slab_id=slab_id)
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        print(f"Error fetching slab {slab_id}: {e}")
        return None


def process_slab(
    slab_id: int,
    filters_json: Dict[str, Any],
    parent_slab_id: Optional[int] = None,
    max_images: int = MAX_IMAGES_PER_SLAB
) -> Optional[Dict[str, Any]]:
    slab_json = fetch_slab(slab_id)
    if slab_json is None:
        return None

    facets = extract_facets_from_slab(slab_id, filters_json)
    image_data_list = extract_image_bytes(slab_json)
    image_url = extract_daz_image_url(slab_json)
    if not image_data_list:
        print(f"Warning: No valid images found for slab {slab_id}")
        return None

    search_text = extract_search_text(slab_json, facets, MAX_TEXT_LENGTH)

    embedder = get_embedder()

    try:
        image_vector = embedder.embed_images([image_data_list]).tolist()
        text_vector = embedder.embed_text(search_text).tolist()
    except Exception as e:
        print(f"Error generating embeddings for slab {slab_id}: {e}")
        return None

    doc: Dict[str, Any] = {
        "id": f"slab-{int(slab_id)}",
        "slab_id": str(int(slab_id)),
        "image_urls": [image_url],
        "search_text": search_text,
        "facets": facets,
        "image_vector": image_vector,
        "text_vector": text_vector,
        "raw": slab_json,
    }

    if parent_slab_id is not None:
        doc["parent_slab_id"] = str(int(parent_slab_id))

    return doc


def main():
    parser = argparse.ArgumentParser(description="Ingest DAZ catalog data into Elasticsearch")
    parser.add_argument("--limit-roots", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-total-slabs", type=int)
    parser.add_argument("--max-images-per-slab", type=int, default=MAX_IMAGES_PER_SLAB)
    parser.add_argument("--no-expand-children", action="store_true")
    parser.add_argument("--recreate-index", action="store_true")
    args = parser.parse_args()

    es = get_es_client()
    create_index(es, args.recreate_index)

    print("Fetching filters...")
    filters_json = get_filters()
    facet_groups = extract_facet_groups(filters_json)
    print(f"Facet groups: {', '.join(facet_groups)}")

    print("Discovering root slab IDs...")
    root_slab_ids = discover_slab_ids(filters_json)
    print(f"Discovered {len(root_slab_ids)} root slab IDs")

    if args.offset > 0:
        root_slab_ids = root_slab_ids[args.offset:]
        print(f"Applied offset {args.offset}, remaining: {len(root_slab_ids)}")

    if args.limit_roots and args.limit_roots < len(root_slab_ids):
        root_slab_ids = root_slab_ids[:args.limit_roots]
        print(f"Limited to {args.limit_roots} root slabs")

    processed_slabs = 0
    max_total_slabs = args.max_total_slabs or float('inf')
    processed_slab_ids: Set[int] = set()
    documents: List[Dict[str, Any]] = []

    print(f"Processing {len(root_slab_ids)} root slabs with {WORKERS} workers...")

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        # Submit all root slabs first
        pending = {executor.submit(process_slab, rid, filters_json, None, args.max_images_per_slab): ("root", rid)
                   for rid in root_slab_ids}

        while pending and processed_slabs < max_total_slabs:
            for fut in as_completed(list(pending.keys())):
                kind, sid = pending.pop(fut)
                try:
                    doc = fut.result()
                except Exception as e:
                    print(f"Error in worker for slab {sid}: {e}")
                    doc = None

                if not doc:
                    continue

                # Deduplicate and account
                slab_id_int = int(doc["slab_id"])
                if slab_id_int in processed_slab_ids:
                    continue

                processed_slab_ids.add(slab_id_int)
                processed_slabs += 1
                documents.append(doc)

                # Expand children only for roots (unless disabled)
                if (kind == "root") and (not args.no_expand_children):
                    child_ids = discover_child_slabs(doc["raw"])
                    print(f"Discovered {len(child_ids)} child slabs for root {sid}")
                    for child_id in child_ids:
                        if processed_slabs >= max_total_slabs:
                            print(f"Reached maximum total slabs limit: {max_total_slabs}")
                            break
                        if child_id in processed_slab_ids:
                            continue
                        pending[executor.submit(
                            process_slab, child_id, filters_json, sid, args.max_images_per_slab
                        )] = ("child", child_id)

                # Batch index
                if len(documents) >= BATCH_SIZE:
                    print(f"Indexing batch of {len(documents)} documents...")
                    bulk_index_documents(es, documents)
                    documents = []

                if processed_slabs >= max_total_slabs:
                    print(f"Reached maximum total slabs limit: {max_total_slabs}")
                    break

    if documents:
        print(f"Indexing final batch of {len(documents)} documents...")
        bulk_index_documents(es, documents)

    print(f"Ingestion complete. Processed {processed_slabs} slabs.")


if __name__ == "__main__":
    main()
