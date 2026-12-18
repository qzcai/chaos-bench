import argparse
import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from chaos_bench.cli import run
from chaos_bench.mistral import analyze


class MistralTests(unittest.TestCase):
    def test_direct_mistral_request_and_markdown_response(self):
        requests = []

        def handler(request):
            requests.append(request)
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), "https://api.mistral.ai/v1/ocr")
            self.assertEqual(request.headers["Authorization"], "Bearer fixture-key")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "mistral-ocr-4-0")
            self.assertEqual(body["include_image_base64"], False)
            self.assertEqual(
                body["document"],
                {
                    "type": "image_url",
                    "image_url": "data:image/png;base64," + base64.b64encode(b"page").decode("ascii"),
                },
            )
            return httpx.Response(200, json={"pages": [{"markdown": "page one"}, {"markdown": "page two"}]})

        client = httpx.Client
        with tempfile.TemporaryDirectory() as directory:
            page = Path(directory) / "page.png"
            page.write_bytes(b"page")
            with patch.dict(os.environ, {"MISTRAL_API_KEY": "fixture-key"}), patch(
                "chaos_bench.mistral.httpx.Client",
                side_effect=lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs),
            ):
                self.assertEqual(analyze(page), "page one\n\npage two")
        self.assertEqual(len(requests), 1)

    def test_azure_foundry_request_and_retry(self):
        attempts = 0

        def handler(request):
            nonlocal attempts
            attempts += 1
            self.assertEqual(str(request.url), "https://example.services.ai.azure.com/providers/mistral/azure/ocr")
            if attempts == 1:
                return httpx.Response(429, headers={"retry-after-ms": "1"})
            return httpx.Response(200, json={"pages": [{"markdown": "actual OCR"}]})

        client = httpx.Client
        with tempfile.TemporaryDirectory() as directory:
            page = Path(directory) / "page.png"
            page.write_bytes(b"page")
            with patch.dict(os.environ, {"MISTRAL_API_KEY": "fixture-key"}), patch(
                "chaos_bench.mistral.httpx.Client",
                side_effect=lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs),
            ), patch("chaos_bench.mistral.time.sleep") as sleep_mock:
                self.assertEqual(
                    analyze(page, endpoint="https://example.services.ai.azure.com/", model="mistral-ocr-4-0", azure=True),
                    "actual OCR",
                )
        self.assertEqual(attempts, 2)
        sleep_mock.assert_called_once()

    def test_rejects_missing_key_endpoint_or_pages(self):
        client = httpx.Client
        with tempfile.TemporaryDirectory() as directory:
            page = Path(directory) / "page.png"
            page.write_bytes(b"page")
            with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "MISTRAL_API_KEY"):
                analyze(page)
            with patch.dict(os.environ, {"MISTRAL_API_KEY": "fixture-key"}):
                with self.assertRaisesRegex(ValueError, "endpoint"):
                    analyze(page, azure=True)
                with patch(
                    "chaos_bench.mistral.httpx.Client",
                    side_effect=lambda **kwargs: client(
                        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"pages": []})),
                        **kwargs,
                    ),
                ), self.assertRaisesRegex(ValueError, "no pages"):
                    analyze(page)

    def test_cli_mistral_azure_resume_uses_stable_origin_and_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "page.png").write_bytes(b"page")
            annotations = root / "annotations.jsonl"
            annotations.write_text(json.dumps({
                "data_id": "page", "image": "page.png", "change": [{"ocr_ans": "test"}]
            }) + "\n")
            args = argparse.Namespace(
                provider="mistral_azure", annotations=annotations, images=root, output=root / "output",
                endpoint="http://127.0.0.1:1234", endpoint_identity="https://origin.test",
                model="mistral-ocr-4-0", analyzer="prebuilt-layout", api_version="2025-11-01",
                parallel=1, resume=False,
            )
            with patch("chaos_bench.cli.analyze_mistral", return_value="test") as analyze_mock:
                run(args)
                analyze_mock.assert_called_once_with(
                    root / "page.png",
                    endpoint="http://127.0.0.1:1234",
                    model="mistral-ocr-4-0",
                    azure=True,
                )
                args.endpoint = "http://127.0.0.1:5678"
                args.resume = True
                run(args)
                self.assertEqual(analyze_mock.call_count, 1)
                args.model = "mistral-ocr-2503"
                with self.assertRaisesRegex(ValueError, "does not match"):
                    run(args)
