import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


def get_secret(key: str, default: Optional[str] = None) -> Optional[str]:
    """Read a secret from environment variables (with .env loaded if present)."""
    value = os.getenv(key)
    if value is None or value == "":
        return default
    return value
