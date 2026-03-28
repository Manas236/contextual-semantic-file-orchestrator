import os
import time
import hashlib
from typing import List, Dict
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions

class FileIndexer:
    def __init__(self, persist_directory: str = "./.context_db", collection_name: str = "code_index"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._get_embedding
        )

    def _get_embedding(self, input: List[str]) -> List[List[float]]:
        return self.model.encode(input).tolist()

    def _get_file_hash(self, file_path: str) -> str:
        with open(file_path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    def index_file(self, file_path: str):
        path = Path(file_path)
        if not path.is_file() or path.suffix in ['.pyc', '.git', '.DS_Store']:
            return

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            file_id = str(path.absolute())
            self.collection.upsert(
                documents=[content],
                metadatas=[{"source": file_id, "hash": self._get_file_hash(file_path)}],
                ids=[file_id]
            )
        except Exception as e:
            print(f"Error indexing {file_path}: {e}")

    def remove_file(self, file_path: str):
        self.collection.delete(ids=[str(Path(file_path).absolute())])

    def search(self, query: str, n_results: int = 5) -> List[Dict]:
        results = self.collection.query(query_texts=[query], n_results=n_results)
        return [
            {"source": meta["source"], "content": doc}
            for doc, meta in zip(results["documents"][0], results["metadatas"][0])
        ]

class IndexChangeHandler(FileSystemEventHandler):
    def __init__(self, indexer: FileIndexer):
        self.indexer = indexer

    def on_modified(self, event):
        if not event.is_directory:
            self.indexer.index_file(event.src_path)

    def on_created(self, event):
        if not event.is_directory:
            self.indexer.index_file(event.src_path)

    def on_deleted(self, event):
        if not event.is_directory:
            self.indexer.remove_file(event.src_path)

def initialize_watcher(path: str, indexer: FileIndexer):
    observer = Observer()
    handler = IndexChangeHandler(indexer)
    observer.schedule(handler, path, recursive=True)
    observer.start()
    return observer

def full_reindex(root_dir: str, indexer: FileIndexer):
    for root, _, files in os.walk(root_dir):
        for file in files:
            indexer.index_file(os.path.join(root, file))