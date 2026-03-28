import os
import logging
from pathlib import Path
from typing import Dict, Any
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Project Paths
    BASE_DIR: Path = Path(__file__).resolve().parent
    VECTOR_DB_PATH: Path = BASE_DIR / "data" / "chroma_db"
    INDEX_DIR: Path = BASE_DIR / "index"
    
    # Embedding Model Configuration
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    DEVICE: str = "cpu"  # Set to 'cuda' if GPU is available
    
    # API Server Configuration
    API_HOST: str = "127.0.0.1"
    API_PORT: int = 8000
    
    # Indexing Configuration
    IGNORE_DIRS: set = {
        ".git", "__pycache__", "node_modules", "venv", ".venv", 
        "env", "dist", "build", ".pytest_cache", ".vscode", ".idea"
    }
    ALLOWED_EXTENSIONS: set = {
        ".py", ".js", ".ts", ".tsx", ".jsx", ".html", 
        ".css", ".md", ".json", ".yaml", ".yml", ".go", ".rs"
    }
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # Logging Configuration
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_prefix="CSFO_", 
        case_sensitive=False
    )

def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()]
    )

# Initialize settings
settings = Settings()

# Ensure required directories exist
settings.VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)
settings.INDEX_DIR.mkdir(parents=True, exist_ok=True)

setup_logging(settings.LOG_LEVEL)