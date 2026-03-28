import os
import chromadb
from pathlib import Path
from typing import List, Dict
from sentence_transformers import SentenceTransformer

class SearchEngine:
    def __init__(self, db_path: str = "./vector_db", model_name: str = "all-MiniLM-L6-v2"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(name="code_base")
        self.model = SentenceTransformer(model_name)
        self.supported_extensions = {".py", ".js", ".ts", ".go", ".rs", ".md", ".txt"}

    def index_directory(self, root_dir: str):
        root = Path(root_dir)
        documents = []
        metadatas = []
        ids = []

        for file_path in root.rglob("*"):
            if file_path.suffix in self.supported_extensions and file_path.is_file():
                try:
                    content = file_path.read_text(encoding="utf-8")
                    if not content.strip():
                        continue
                    
                    ids.append(str(file_path.absolute()))
                    documents.append(content[:2000])  # Chunk limit
                    metadatas.append({"path": str(file_path.absolute()), "ext": file_path.suffix})
                except Exception as e:
                    print(f"Skipping {file_path}: {e}")

        if documents:
            embeddings = self.model.encode(documents).tolist()
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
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
                "path": results['metadatas'][0][i]['path'],
                "content": results['documents'][0][i],
                "score": results['distances'][0][i]
            })
        return output

    def delete_index(self):
        self.client.delete_collection("code_base")
        self.collection = self.client.get_or_create_collection(name="code_base")