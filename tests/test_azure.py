import os
import tempfile
import unittest
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import httpx

from chaos_bench.azure import analyze
from chaos_bench.cli import run


class AzureTests(unittest.TestCase):
    def test_resume_uses_stable_origin_not_gateway_port(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "page.png").write_bytes(b"page")
            annotations = root / "annotations.jsonl"
            annotations.write_text(json.dumps({
                "data_id": "page", "image": "page.png", "change": [{"ocr_ans": "test"}]
            }) + "\n")
            args = argparse.Namespace(
                annotations=annotations, images=root, output=root / "output",
                endpoint="http://127.0.0.1:1234", endpoint_identity="https://origin.test",
                analyzer="prebuilt-layout", api_version="2025-11-01", parallel=1, resume=False,
            )
            with patch("chaos_bench.cli.analyze", return_value="test") as analyze_mock:
                run(args)
                args.endpoint = "http://127.0.0.1:5678"
                args.resume = True
                run(args)
                self.assertEqual(analyze_mock.call_count, 1)
                args.endpoint_identity = "https://different.test"
                with self.assertRaisesRegex(ValueError, "does not match"):
                    run(args)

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
