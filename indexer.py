import os
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
from pathlib import Path

class FileIndexer:
    def __init__(self, db_path: str = "./vectordb", model_name: str = 'all-MiniLM-L6-v2'):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(name="codebase_context")
        self.model = SentenceTransformer(model_name)

    def _get_files(self, directory: str, ignore_patterns: List[str] = None) -> List[Path]:
        ignore_patterns = ignore_patterns or ['.git', '__pycache__', 'node_modules', '.venv', 'venv']
        file_list = []
        for root, dirs, files in os.walk(directory):
            dirs[:] = [d for d in dirs if d not in ignore_patterns]
            for file in files:
                if not any(file.endswith(ext) for ext in ['.py', '.js', '.ts', '.md', '.go', '.rs']):
                    continue
                file_list.append(Path(root) / file)
        return file_list

    def index_directory(self, directory: str):
        files = self._get_files(directory)
        documents = []
        metadatas = []
        ids = []

        for file_path in files:
            try:
                content = file_path.read_text(encoding='utf-8', errors='ignore')
                if not content.strip():
                    continue
                # Chunking could be implemented here for large files
                documents.append(content[:10000]) 
                metadatas.append({"path": str(file_path), "filename": file_path.name})
                ids.append(str(file_path.absolute()))
            except Exception as e:
                print(f"Skipping {file_path}: {e}")

        if documents:
            embeddings = self.model.encode(documents).tolist()
            self.collection.upsert(
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
                ids=ids
            )

    def query(self, prompt: str, n_results: int = 5) -> List[Dict[str, Any]]:
        query_embedding = self.model.encode([prompt]).tolist()
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results
        )
        
        formatted_results = []
        if not results['ids'] or not results['ids'][0]:
            return formatted_results

        for i in range(len(results['ids'][0])):
            formatted_results.append({
                "id": results['ids'][0][i],
                "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                "document": (results['documents'][0][i] or "")[:200] + "..."
            })
        return formatted_results

if __name__ == "__main__":
    indexer = FileIndexer()