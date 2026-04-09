"""URL validation helpers."""

from urllib.parse import urlparse


def is_http_url(url: str) -> bool:
    """Return True when a URL is an absolute HTTP or HTTPS URL."""

    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
