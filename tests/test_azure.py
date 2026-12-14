import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from chaos_bench.azure import analyze


class AzureTests(unittest.TestCase):
    def test_empty_accepted_body_and_poll(self):
        requests = []

        def handler(request):
            requests.append(request)
            if request.method == "POST":
                self.assertEqual(request.content, b"page")
                return httpx.Response(202, headers={"Operation-Location": "https://example.test/operation"})
            return httpx.Response(200, json={
                "status": "Succeeded", "result": {"contents": [{"markdown": "actual OCR"}]},
            })

        client = httpx.Client
        with tempfile.TemporaryDirectory() as directory:
            page = Path(directory) / "page.png"
            page.write_bytes(b"page")
            with patch.dict(os.environ, {"AZURE_CU_KEY": "fixture"}), patch(
                "chaos_bench.azure.httpx.Client",
                side_effect=lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs),
            ):
                self.assertEqual(analyze(page, "https://example.test", "prebuilt-layout", "2025-11-01"), "actual OCR")
        self.assertEqual([request.method for request in requests], ["POST", "GET"])

    def test_rejects_missing_operation_header(self):
        client = httpx.Client
        with tempfile.TemporaryDirectory() as directory:
            page = Path(directory) / "page.png"
            page.write_bytes(b"page")
            with patch.dict(os.environ, {"AZURE_CU_KEY": "fixture"}), patch(
                "chaos_bench.azure.httpx.Client",
                side_effect=lambda **kwargs: client(
                    transport=httpx.MockTransport(lambda request: httpx.Response(202)), **kwargs,
                ),
            ), self.assertRaisesRegex(ValueError, "Operation-Location"):
                analyze(page, "https://example.test", "prebuilt-layout", "2025-11-01")
