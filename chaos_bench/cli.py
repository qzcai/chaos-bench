from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from .azure import analyze
from .evaluate import page_recall, summarize
from .mistral import DEFAULT_MISTRAL_ENDPOINT, DEFAULT_MISTRAL_MODEL, analyze as analyze_mistral


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def records(path: Path, images: Path) -> list[dict]:
    result = []
    ids = set()
    root = images.resolve()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        name, relative, changes = row["data_id"], row["image"], row["change"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in ids:
            raise ValueError(f"Invalid or duplicate page ID: {name!r}")
        if not isinstance(relative, str) or not (root / relative).resolve().is_relative_to(root):
            raise ValueError(f"Invalid image path for {name}.")
        if not isinstance(changes, list) or not changes:
            raise ValueError(f"Page {name} has no annotated changes.")
        page_recall("", changes)
        ids.add(name)
        result.append(row)
    if not result:
        raise ValueError("No annotations found.")
    return result


def run(args: argparse.Namespace) -> None:
    annotations = records(args.annotations, args.images)
    if args.parallel < 1:
        raise ValueError("Parallelism must be positive.")
    provider = getattr(args, "provider", "azure_cu")
    images_digest = {
        row["data_id"]: hashlib.sha256((args.images / row["image"]).read_bytes()).hexdigest()
        for row in annotations
    }
    annotations_digest = hashlib.sha256(args.annotations.read_bytes()).hexdigest()
    if provider == "azure_cu":
        if not args.endpoint:
            raise ValueError("--endpoint is required for provider 'azure_cu'.")
        identity = {
            "annotationsSha256": annotations_digest,
            "endpoint": (args.endpoint_identity or args.endpoint).rstrip("/"), "analyzer": args.analyzer,
            "apiVersion": args.api_version,
            "images": images_digest,
        }
        infer = lambda image: analyze(image, args.endpoint, args.analyzer, args.api_version)
    elif provider in {"mistral", "mistral_azure"}:
        azure = provider == "mistral_azure"
        endpoint = args.endpoint or (None if azure else DEFAULT_MISTRAL_ENDPOINT)
        if not endpoint:
            raise ValueError("--endpoint is required for provider 'mistral_azure'.")
        model = getattr(args, "model", DEFAULT_MISTRAL_MODEL)
        identity = {
            "annotationsSha256": annotations_digest,
            "provider": provider,
            "endpoint": (args.endpoint_identity or endpoint).rstrip("/"),
            "model": model,
            "images": images_digest,
        }
        infer = lambda image: analyze_mistral(image, endpoint=endpoint, model=model, azure=azure)
    else:
        raise ValueError(f"Unsupported provider: {provider!r}")

    args.output.mkdir(parents=True, exist_ok=True)
    identity_path = args.output / "identity.json"
    if identity_path.exists():
        if not args.resume or json.loads(identity_path.read_bytes()) != identity:
            raise ValueError("Existing output does not match the requested run, or --resume was not set.")
    else:
        write_json(identity_path, identity)

    def evaluate(row: dict) -> dict:
        page = row["data_id"]
        prediction = args.output / "predictions" / f"{page}.json"
        try:
            if args.resume and prediction.is_file():
                text = json.loads(prediction.read_bytes())["text"]
            else:
                text = infer(args.images / row["image"])
                write_json(prediction, {"text": text})
        except (httpx.HTTPError, OSError, ValueError, RuntimeError, TimeoutError) as error:
            return {"id": page, "status": "inference_error", "recall": None, "error": str(error)}
        try:
            score, hits = page_recall(text, row["change"])
        except (ValueError, TypeError) as error:
            return {"id": page, "status": "evaluation_error", "recall": None, "error": str(error)}
        return {"id": page, "status": "scored", "recall": score, "hits": hits}

    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        results = list(executor.map(evaluate, annotations))
    summary = summarize(results)
    write_json(args.output / "results.json", results)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run independent CHAOS-Bench evaluation.")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("run")
    evaluate.add_argument("--annotations", type=Path, required=True)
    evaluate.add_argument("--images", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--provider", choices=("azure_cu", "mistral", "mistral_azure"), default="azure_cu")
    evaluate.add_argument("--endpoint")
    evaluate.add_argument("--endpoint-identity", help="Stable origin identity when a local gateway forwards requests.")
    evaluate.add_argument("--analyzer", default="prebuilt-layout")
    evaluate.add_argument("--api-version", default="2025-11-01")
    evaluate.add_argument("--model", default=DEFAULT_MISTRAL_MODEL)
    evaluate.add_argument("--parallel", type=int, default=2)
    evaluate.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
