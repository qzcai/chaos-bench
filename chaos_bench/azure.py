from __future__ import annotations

import os
import time
from pathlib import Path
from urllib.parse import quote

import httpx


def analyze(
    image: Path, endpoint: str, analyzer: str, api_version: str, timeout: float = 900,
) -> str:
    key = os.environ.get("AZURE_CU_KEY")
    if not key:
        raise RuntimeError("AZURE_CU_KEY is required.")
    url = f"{endpoint.rstrip('/')}/contentunderstanding/analyzers/{quote(analyzer, safe='')}:analyzeBinary"
    deadline = time.monotonic() + timeout
    with httpx.Client(timeout=120, headers={"Ocp-Apim-Subscription-Key": key}) as client:
        response = client.post(
            url, params={"api-version": api_version},
            headers={"Content-Type": "image/png"}, content=image.read_bytes(),
        )
        response.raise_for_status()
        operation = response.headers.get("Operation-Location")
        if not operation:
            raise ValueError("CU analyze response is missing Operation-Location.")
        while time.monotonic() < deadline:
            response = client.get(operation)
            response.raise_for_status()
            payload = response.json()
            status = str(payload.get("status", "")).lower()
            if status == "succeeded":
                contents = (payload.get("result") or {}).get("contents")
                if not isinstance(contents, list) or not contents:
                    raise ValueError("CU response has no document contents.")
                markdown = [item.get("markdown") for item in contents if isinstance(item, dict)]
                if len(markdown) != len(contents) or any(not isinstance(value, str) for value in markdown):
                    raise ValueError("CU response is missing document markdown.")
                return "\n".join(markdown)
            if status in {"failed", "canceled", "cancelled"}:
                raise RuntimeError(f"CU analysis ended with status {status}.")
            if status not in {"running", "notstarted"}:
                raise ValueError(f"Unexpected CU operation status: {status!r}.")
            time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
    raise TimeoutError("CU analysis did not complete before the deadline.")
