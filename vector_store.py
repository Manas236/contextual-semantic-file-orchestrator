import os
import chromadb
from pathlib import Path
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer

class VectorStore:
    def __init__(self, collection_name: str = "code_context", persist_dir: str = ".vector_db"):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def _get_file_content(self, file_path: Path) -> str:
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except Exception:
            return ""

    def index_directory(self, root_path: str, ignore_dirs: List[str] = None):
        if ignore_dirs is None:
            ignore_dirs = {'.git', '__pycache__', 'node_modules', '.venv', '.idea', '.vscode'}
        
        root = Path(root_path)
        files_to_index = []
        
        for path in root.rglob('*'):
            if path.is_file() and not any(part in ignore_dirs for part in path.parts):
                content = self._get_file_content(path)
                if content:
                    files_to_index.append((str(path), content))

        if not files_to_index:
            return

        paths, contents = zip(*files_to_index)
        embeddings = self.model.encode(list(contents)).tolist()
        
        self.collection.add(
            ids=list(paths),
            documents=list(contents),
            embeddings=embeddings,
            metadatas=[{"filename": p} for p in paths]
        )

    def search(self, query: str, n_results: int = 5) -> List[Dict]:
        query_embedding = self.model.encode(query).tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        output = []
        for i in range(len(results['ids'][0])):
            output.append({
                "file": results['ids'][0][i],
                "content": results['documents'][0][i],
                "metadata": results['metadatas'][0][i]
            })
        return output

    def clear_index(self):
        ids = self.collection.get()['ids']
        if ids:
            self.collection.delete(ids=ids)

    def get_status(self) -> Dict:
        return {
            "indexed_files": self.collection.count()
        }