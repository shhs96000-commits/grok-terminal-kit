"""Zero-dependency CLI and chat workbench for the xAI Grok API."""

from .client import GrokAPIError, GrokClient, GrokConfigError
from .session import ChatSession

__all__ = [
    "ChatSession",
    "GrokAPIError",
    "GrokClient",
    "GrokConfigError",
    "__version__",
]

__version__ = "0.1.0"
