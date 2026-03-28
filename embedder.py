import os
import hashlib
from typing import List, Dict, Any
from pathlib import Path
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

class Embedder:
    def __init__(self, persist_directory: str = ".vector_store", model_name: str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name="codebase_context")

    def _get_file_hash(self, file_path: str) -> str:
        return hashlib.md5(Path(file_path).read_bytes()).hexdigest()

    def embed_text(self, text: str) -> List[float]:
        return self.model.encode(text).tolist()

    def add_document(self, file_path: str, content: str):
        file_id = str(Path(file_path).absolute())
        file_hash = self._get_file_hash(file_path)
        
        # Upsert logic: delete existing if changed
        existing = self.collection.get(ids=[file_id])
        if existing['ids']:
            if existing['metadatas'][0].get('hash') == file_hash:
                return
            self.collection.delete(ids=[file_id])

        self.collection.add(
            embeddings=[self.embed_text(content)],
            documents=[content],
            metadatas=[{"hash": file_hash, "path": file_path}],
            ids=[file_id]
        )

    def search(self, query: str, n_results: int = 3) -> List[Dict[str, Any]]:
        results = self.collection.query(
            query_embeddings=[self.embed_text(query)],
            n_results=n_results
        )
        return [
            {"path": meta['path'], "content": doc}
            for meta, doc in zip(results['metadatas'][0], results['documents'][0])
        ]

class FileWatchHandler(FileSystemEventHandler):
    def __init__(self, embedder: Embedder):
        self.embedder = embedder

    def on_modified(self, event):
        if not event.is_directory and self._is_target(event.src_path):
            self._process(event.src_path)

    def _is_target(self, path: str) -> bool:
        return path.endswith(('.py', '.md', '.txt', '.js', '.ts'))

    def _process(self, path: str):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
            self.embedder.add_document(path, content)
        except Exception as e:
            print(f"Error processing {path}: {e}")

def start_watcher(directory: str, embedder: Embedder):
    observer = Observer()
    handler = FileWatchHandler(embedder)
    observer.schedule(handler, directory, recursive=True)
    observer.start()
    return observer

def index_directory(directory: str, embedder: Embedder):
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(('.py', '.md', '.txt', '.js', '.ts')):
                path = os.path.join(root, file)
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        embedder.add_document(path, f.read())
                except Exception:
                    continue