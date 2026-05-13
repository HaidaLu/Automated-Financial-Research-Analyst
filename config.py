"""
automatically read configs from .env/enviornment variables
"""

from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # API Keys
    DASHSCOPE_API_KEY: Optional[str] = ""
    BOCHAAI_API_KEY: Optional[str] = ""

    # LLM Configs
    LLM_MODEL: Optional[str] = "qwen-max"
    LLM_BASE_URL: Optional[str] = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # Embedding Configs
    EMBEDDING_MODEL: str = "text-embedding-v4"
    EMBEDDING_DIMENSIONS: int = 1024

    # Bochaai configs
    BOCHAAI_BASE_URL: str = "https://api.bochaai.com/v1"

    # Database configs
    DATABASE_URL: str = "sqlite:///./database/finance.db"
    DATABASE_PATH: str = "./database/finance.db"

    # Milvus configs
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    MILVUS_COLLECTION: str = "finance_reports"

    # PDF path
    SAMPLE_PDF_PATH: str = "data/中金公司2025年中期报告.pdf"

    # code executor configs
    CODE_EXECUTOR_TIMEOUT: int = 30
    CODE_EXECUTOR_MAX_OUTPUT: int = 10000

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"  

settings = Settings()


def print_config_status():
    print("=" * 40)
    print("Current Configuration Status:")
    print(f"DASHSCOPE_API_KEY: {'Set' if settings.DASHSCOPE_API_KEY else 'Not Set'}")
    print(f"BOCHAAI_API_KEY: {'Set' if settings.BOCHAAI_API_KEY else 'Not Set'}")
    print(f"Database path: {settings.DATABASE_PATH}")
    print("=" * 40)