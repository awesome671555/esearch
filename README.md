# DAZ Search

A search engine for DAZ 3D catalog using Elasticsearch dense vectors and CLIP embeddings.

## Features

- Text-to-image search using CLIP embeddings
- Image-to-image search using CLIP embeddings
- Faceted filtering
- Automatic ingestion of DAZ catalog data
- FastAPI web service
- FastAPI Web UI for testing

## Requirements

- Docker and Docker Compose
- Python 3.11+ (for running scripts locally)

## Setup

1. Clone this repository
2. Copy `.env.example` to `.env` and adjust settings if needed
3. Build and start the services:
    ```bash
    make build
    make up
    ```
4. Wait for Elasticsearch and Kibana to start, then ingest data:
    ```bash
    # Ingest a sample of data (10 root slabs, up to 20 total)
    make ingest-sample
    
    # Ingest more data (100 root slabs, up to 300 total)
    make ingest-full
    
    # Ingest only root slabs (no children)
    make ingest-no-children
    
    # Custom ingestion with specific parameters
    make ingest ARGS="--limit-roots 50 --max-total-slabs 150 --max-images-per-slab 3"
    ```

## Services

- UI: http://localhost:8000
- API Docs: http://localhost:8000/docs
- Elasticsearch: http://localhost:9200
- Kibana: http://localhost:5601

## API Endpoints

### Health Check

```
GET /health
```

Returns the status of the API, Elasticsearch URL, index name, model information, and embedding dimensions.

### Filters

```
GET /filters
```

Returns the filters JSON from the DAZ API.

### Document Retrieval

```
GET /doc/{slab_id}
```

Returns a document by slab_id.

### Text Search

```
POST /search/text
Content-Type: application/json

{
  "query": "your search query",
  "k": 20,
  "num_candidates": 200,
  "facets": {
    "Category": "Characters",
    "Gender": ["Male", "Female"]
  }
}
```

Searches for images using a text query.

### Image Search

```
POST /search/image
Content-Type: multipart/form-data

file: [image file]
k: 20
num_candidates: 200
facets_json: {"Category": "Characters", "Gender": ["Male", "Female"]}
```

Searches for images using an image query.

## Development

### Project Structure

```
.
├─ docker-compose.yml
├─ .env.example
├─ Makefile
├─ app/
│  ├─ Dockerfile
│  ├─ requirements.txt
│  └─ app/
│     ├─ config.py
│     ├─ embeddings.py
│     ├─ es_index.py
│     ├─ facets.py
│     ├─ search.py
│     └─ main.py
└─ scripts/
   ├─ ingest_daz.py
   └─ recreate_index.py
```

### Makefile Commands

- `make build`: Build the Docker images
- `make up`: Start the Docker containers
- `make down`: Stop the Docker containers
- `make logs`: Show the logs from all containers
- `make recreate-index`: Recreate the Elasticsearch index
- `make ingest`: Run the ingestion script with custom arguments
- `make ingest-sample`: Run the ingestion script with a small sample
- `make ingest-full`: Run the ingestion script with a larger dataset
- `make ingest-no-children`: Run the ingestion script without expanding child slabs
