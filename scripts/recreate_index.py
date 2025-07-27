#!/usr/bin/env python
import os
import sys

# Add the parent directory to the path so we can import the app modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../app')))

from app.es_index import create_index, get_es_client


def main():
    """Recreate the Elasticsearch index."""
    print("Recreating Elasticsearch index...")
    es = get_es_client()
    create_index(es, recreate=True)
    print("Index recreation complete.")

if __name__ == "__main__":
    main()
