import os
import hashlib
import logging
from pathlib import Path
from typing import List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("utils")

def get_file_hash(file_path: Path) -> str:
    """Generate SHA-256 hash to track file changes."""
    hasher = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        return hasher.hexdigest()
    except (IOError, OSError) as e:
        logger.error(f"Error hashing file {file_path}: {e}")
        return ""

def is_ignored(path: Path, ignore_patterns: List[str]) -> bool:
    """Check if a path matches any ignore patterns."""
    for pattern in ignore_patterns:
        if pattern in str(path):
            return True
    return False

def get_all_files(directory: str, extensions: List[str], ignore_patterns: Optional[List[str]] = None) -> List[Path]:
    """Recursively list files based on extensions."""
    ignore_patterns = ignore_patterns or [".git", "__pycache__", ".venv", "node_modules", ".chroma"]
    target_dir = Path(directory)
    files = []
    
    for path in target_dir.rglob("*"):
        if path.is_file() and path.suffix in extensions:
            if not is_ignored(path, ignore_patterns):
                files.append(path)
    return files

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
    """Simple sliding window text chunker."""
    if not text:
        return []
    
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
        
    return chunks

def ensure_directory(directory: str):
    """Ensure a directory exists."""
    os.makedirs(directory, exist_ok=True)