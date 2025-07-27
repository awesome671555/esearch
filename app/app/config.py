import os
from typing import Optional

# Elasticsearch configuration
ES_URL = os.getenv("ES_URL", "http://localhost:9200")
INDEX_NAME = os.getenv("INDEX_NAME", "daz_catalog")

# CLIP model configuration
MODEL_NAME = os.getenv("MODEL_NAME", "ViT-B-32")
MODEL_PRETRAINED = os.getenv("MODEL_PRETRAINED", "openai")

# Search parameters
KNN_K = int(os.getenv("KNN_K", "20"))
NUM_CANDIDATES = int(os.getenv("NUM_CANDIDATES", "200"))

# Ingestion parameters
MAX_IMAGES_PER_SLAB = int(os.getenv("MAX_IMAGES_PER_SLAB", "5"))

# API configuration
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))

# DAZ API endpoints
FILTERS_URL = "https://www.daz3d.com/dazstatic/slab/getFilters?all=true&compress=false"
SLAB_URL_TEMPLATE = "https://www.daz3d.com/dazApi/slab/{slab_id}"

# Constants
MAX_TEXT_LENGTH = 6000
MAX_FACET_VALUE_LENGTH = 400