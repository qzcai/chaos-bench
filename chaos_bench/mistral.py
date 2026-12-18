from __future__ import annotations

import base64
import os
import time
from collections.abc import Mapping
from pathlib import Path

import httpx

DEFAULT_MISTRAL_ENDPOINT = "https://api.mistral.ai"
DEFAULT_MISTRAL_MODEL = "mistral-ocr-4-0"
MISTRAL_OCR_PATH = "/v1/ocr"
AZURE_MISTRAL_OCR_PATH = "/providers/mistral/azure/ocr"
MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _retry_delay(headers: Mapping[str, str], attempt: int) -> float:
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(name)
        if not value:
            continue
        try:
            delay = float(value) * scale
            if delay > 0:
                return min(delay, 30.0)
        except ValueError:
            pass
    return min(2.0 * (2**attempt), 20.0)


def analyze(
    image: Path,
    endpoint: str | None = None,
    model: str = DEFAULT_MISTRAL_MODEL,
    *,
    azure: bool = False,
    timeout: float = 180,
    max_retries: int = 6,
) -> str:
    key = os.environ.get("MISTRAL_API_KEY")
    if not key:
        raise RuntimeError("MISTRAL_API_KEY is required.")
    if not model:
        raise ValueError("Mistral OCR model is required.")
    if azure:
        if not endpoint:
            raise ValueError("Mistral Azure endpoint is required.")
        url = f"{endpoint.rstrip('/')}{AZURE_MISTRAL_OCR_PATH}"
    else:
        url = f"{(endpoint or DEFAULT_MISTRAL_ENDPOINT).rstrip('/')}{MISTRAL_OCR_PATH}"
    media_type = MEDIA_TYPES.get(image.suffix.lower())
    if not media_type:
        raise ValueError(f"Unsupported image type for Mistral OCR: {image.suffix!r}.")

    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "document": {
            "type": "image_url",
            "image_url": f"data:{media_type};base64,{encoded}",
        },
        "include_image_base64": False,
    }
    deadline = time.monotonic() + timeout
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=timeout, headers=headers) as client:
        for attempt in range(max_retries + 1):
            response = client.post(url, json=payload)
            if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Mistral OCR did not complete before the deadline.")
                time.sleep(min(_retry_delay(response.headers, attempt), remaining))
                continue
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Mistral OCR response must be a JSON object.")
            pages = data.get("pages")
            if not isinstance(pages, list) or not pages:
                raise ValueError("Mistral OCR response has no pages.")
            markdown = [page.get("markdown") for page in pages if isinstance(page, dict)]
            if len(markdown) != len(pages) or any(not isinstance(value, str) for value in markdown):
                raise ValueError("Mistral OCR response is missing page markdown.")
            return "\n\n".join(markdown)
    raise RuntimeError("Mistral OCR exhausted its retry budget.")
