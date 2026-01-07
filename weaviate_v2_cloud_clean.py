#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
weaviate_v2_cloud.py

Ingest PDF mechanical drawings into Weaviate Cloud:
- Convert each PDF page to an image (PNG)
- (Optional) Generate a geometry-only caption with OpenAI (vision)
- Store image (base64) + caption + metadata in Weaviate
- Use Vertex AI Multi2Vec (Google) as Weaviate vectorizer (requires short-lived OAuth token)

Secrets are loaded from environment variables (optionally via a .env file).

Author: (your name)
License: MIT (or your choice)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

import weaviate
from weaviate.classes.init import Auth
from weaviate.classes.config import Configure, DataType, Property

from google.oauth2 import service_account
from google.auth.transport.requests import Request as GoogleRequest

from pdf2image import convert_from_path

try:
    from openai import OpenAI
except Exception:  # OpenAI is optional if you set --no-caption
    OpenAI = None  # type: ignore


# -----------------------------
# Config / Environment
# -----------------------------

def env_required(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise RuntimeError(f"Missing required env var: {name}")
    return v


def to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def load_vertex_token(sa_path: Path) -> tuple[service_account.Credentials, str, str]:
    """
    Returns (credentials, access_token, project_id) from a service account file.
    Token is short-lived (~1h); refresh periodically for long ingestions.
    """
    scopes = ["https://www.googleapis.com/auth/cloud-platform"]
    creds = service_account.Credentials.from_service_account_file(str(sa_path), scopes=scopes)
    creds.refresh(GoogleRequest())
    token = creds.token
    if not token:
        raise RuntimeError("Unable to obtain Vertex OAuth token (creds.token is empty).")
    # Read project_id from JSON to avoid mismatch
    sa = json.loads(sa_path.read_text(encoding="utf-8"))
    project_id = sa.get("project_id")
    if not project_id:
        raise RuntimeError("project_id not found in service account JSON.")
    return creds, token, project_id


def start_vertex_token_refresher(client: weaviate.WeaviateClient, sa_path: Path, every_seconds: int = 55 * 60) -> None:
    """
    Refresh the Vertex OAuth token periodically and update Weaviate client headers.
    Uses an internal header hook (works with weaviate-client v4).
    """

    def _loop() -> None:
        while True:
            time.sleep(every_seconds)
            try:
                _, token, _ = load_vertex_token(sa_path)
                # Update header used by the multi2vec-google integration
                client._connection._headers["X-Goog-Vertex-Api-Key"] = token  # noqa: SLF001 (internal)
                print("🔄 Vertex token refreshed")
            except Exception as e:
                # Keep going; next refresh may succeed
                print(f"⚠️ Vertex token refresh failed: {e}")

    t = threading.Thread(target=_loop, daemon=True)
    t.start()


def ensure_collection(
    client: weaviate.WeaviateClient,
    name: str,
    *,
    project_id: str,
    location: str,
    model_id: str,
    image_weight: float,
    text_weight: float,
) -> None:
    if client.collections.exists(name):
        return

    client.collections.create(
        name=name,
        properties=[
            Property(name="name", data_type=DataType.TEXT),
            Property(name="source_pdf", data_type=DataType.TEXT),
            Property(name="page_index", data_type=DataType.INT),
            Property(name="mediaType", data_type=DataType.TEXT),
            Property(name="image_b64", data_type=DataType.BLOB),
            Property(name="caption", data_type=DataType.TEXT),
        ],
        vectorizer_config=Configure.Vectorizer.multi2vec_google(
            project_id=project_id,
            location=location,
            model_id=model_id,
            image_fields=["image_b64"],
            text_fields=["caption"],
            weights={"imageFields": image_weight, "textFields": text_weight},
        ),
    )


def build_openai_client() -> Optional["OpenAI"]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    if OpenAI is None:
        raise RuntimeError("OPENAI_API_KEY is set but the 'openai' package is not installed.")
    return OpenAI(api_key=api_key)


def describe_mechanical_part(openai_client: "OpenAI", image_b64: str, *, model: str) -> str:
    """
    Generate a geometry-only description of a mechanical part.
    NOTE: Keep prompt stable to keep your embeddings consistent over time.
    """
    resp = openai_client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=350,
        messages=[
            {
                "role": "system",
                "content": (
                    "Sei un esperto di disegno meccanico. "
                    "Descrivi SOLO la geometria del pezzo rappresentato (forme, feature, fori, tasche, raggi, smussi, filetti se visibili). "
                    "IGNORA testo, quote, tabelle, bordi del foglio, cartigli e qualsiasi annotazione."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Descrivi la geometria del pezzo in modo chiaro e compatto."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                ],
            },
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def ingest_pdfs(
    collection,
    pdf_dir: Path,
    img_dir: Path,
    *,
    dpi: int,
    openai_client: Optional["OpenAI"],
    openai_model: str,
    sleep_s: float,
) -> None:
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"⚠️ No PDFs found in: {pdf_dir}")
        return

    img_dir.mkdir(parents=True, exist_ok=True)

    for pdf in pdfs:
        try:
            pages = convert_from_path(str(pdf), dpi=dpi)
        except Exception as e:
            print(f"❌ Failed converting PDF {pdf.name}: {e}")
            continue

        for i, page in enumerate(pages, start=1):
            out = img_dir / f"{pdf.stem}_pag{i}.png"
            try:
                page.save(out, "PNG")
                img_b64 = to_b64(out)

                caption = ""
                if openai_client is not None:
                    try:
                        caption = describe_mechanical_part(openai_client, img_b64, model=openai_model)
                    except Exception as e:
                        print(f"⚠️ Caption failed for {out.name}: {e}")
                        caption = ""

                collection.data.insert(
                    {
                        "name": out.name,
                        "source_pdf": pdf.name,
                        "page_index": i,
                        "mediaType": "image",
                        "image_b64": img_b64,
                        "caption": caption,
                    }
                )
                print(f"✅ Inserted: {out.name}")

                if sleep_s > 0:
                    time.sleep(sleep_s)

            except Exception as e:
                print(f"❌ Error on {pdf.name} page {i} ({out.name}): {e}")
                continue


def main() -> None:
    load_dotenv()  # loads .env if present

    parser = argparse.ArgumentParser(description="Ingest PDFs into Weaviate (Multi2Vec Google + optional OpenAI captions).")
    parser.add_argument("--pdf-dir", type=Path, default=Path(os.getenv("PDF_DIR", "data/pdf")), help="Directory with PDF files.")
    parser.add_argument("--img-dir", type=Path, default=Path(os.getenv("IMG_DIR", "data/pdf_pages")), help="Where to store rendered PNG pages.")
    parser.add_argument("--dpi", type=int, default=int(os.getenv("PDF_DPI", "100")), help="DPI used to render PDF pages.")
    parser.add_argument("--collection", type=str, default=os.getenv("WEAVIATE_COLLECTION", "Sinde"), help="Weaviate collection name.")
    parser.add_argument("--no-caption", action="store_true", help="Disable OpenAI caption generation.")
    parser.add_argument("--openai-model", type=str, default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), help="OpenAI model for captions.")
    parser.add_argument("--sleep", type=float, default=float(os.getenv("INSERT_SLEEP_S", "0")), help="Sleep between inserts (seconds).")

    parser.add_argument("--vertex-location", type=str, default=os.getenv("VERTEX_LOCATION", "us-central1"), help="Vertex AI location/region.")
    parser.add_argument("--vertex-model-id", type=str, default=os.getenv("VERTEX_MODEL_ID", "multimodalembedding@001"), help="Vertex embedding model id.")
    parser.add_argument("--image-weight", type=float, default=float(os.getenv("MM_IMAGE_WEIGHT", "0.5")), help="Multi2Vec weight for image fields.")
    parser.add_argument("--text-weight", type=float, default=float(os.getenv("MM_TEXT_WEIGHT", "0.5")), help="Multi2Vec weight for text fields.")

    parser.add_argument("--service-account", type=Path, default=Path(os.getenv("GCP_SERVICE_ACCOUNT_JSON", "sa.json")),
                        help="Path to GCP service account JSON used to get Vertex token.")
    args = parser.parse_args()

    weaviate_url = env_required("WEAVIATE_URL")
    weaviate_api_key = env_required("WEAVIATE_API_KEY")

    if not args.service_account.exists():
        raise RuntimeError(f"Service account JSON not found: {args.service_account}")

    _, vertex_token, project_id = load_vertex_token(args.service_account)

    client = weaviate.connect_to_weaviate_cloud(
        cluster_url=weaviate_url,
        auth_credentials=Auth.api_key(weaviate_api_key),
        headers={"X-Goog-Vertex-Api-Key": vertex_token},
    )

    try:
        start_vertex_token_refresher(client, args.service_account)

        ensure_collection(
            client,
            args.collection,
            project_id=project_id,
            location=args.vertex_location,
            model_id=args.vertex_model_id,
            image_weight=args.image_weight,
            text_weight=args.text_weight,
        )

        collection = client.collections.get(args.collection)

        openai_client = None if args.no_caption else build_openai_client()
        if openai_client is None and not args.no_caption:
            print("ℹ️ OPENAI_API_KEY not set; captions will be skipped. Use --no-caption to silence this message.")

        ingest_pdfs(
            collection,
            args.pdf_dir,
            args.img_dir,
            dpi=args.dpi,
            openai_client=openai_client,
            openai_model=args.openai_model,
            sleep_s=args.sleep,
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
