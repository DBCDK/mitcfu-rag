import requests
import os
import io
import json
import logging
from datetime import datetime
from typing import Any
from urllib.parse import urlparse
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_unstructured.document_loaders import UnstructuredLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _normalize_pdf_metadata(raw_metadata: dict[str, Any]) -> dict[str, Any]:
    """Normalize pypdf document info into flat, lowercase metadata keys.

    Mirrors the behaviour previously provided by langchain_community's PyPDFLoader:
    keys lose their leading "/" and are lowercased, PDF dates ("D:YYYYmmddHHMMSS+HH'MM'")
    are converted to ISO 8601 and string values are stripped.
    """
    metadata: dict[str, Any] = {}
    for key, value in raw_metadata.items():
        if type(value) not in (str, int):
            value = str(value)
        key = key.lstrip("/").lower()
        if key in ("creationdate", "moddate"):
            try:
                metadata[key] = datetime.strptime(value.replace("'", ""), "D:%Y%m%d%H%M%S%z").isoformat("T")
            except ValueError:
                metadata[key] = value
        elif isinstance(value, str):
            metadata[key] = value.strip()
        else:
            metadata[key] = value
    return metadata


def _load_pdf(pdf_source: str | io.BytesIO, source: str) -> list[Document]:
    """Load a PDF (path or in-memory bytes) into one Document per page."""
    reader = PdfReader(pdf_source)
    doc_metadata = _normalize_pdf_metadata(
        {"producer": "PyPDF", "creator": "PyPDF", "creationdate": ""} | dict(reader.metadata or {})
    ) | {"source": source, "total_pages": len(reader.pages)}

    documents = []
    for page_number, page in enumerate(reader.pages):
        documents.append(
            Document(
                page_content=page.extract_text(extraction_mode="plain").strip(),
                metadata=doc_metadata | {"page": page_number, "page_label": reader.page_labels[page_number]},
            )
        )
    return documents


class GenericParser:
    def __init__(self, allowed_domains=None):
        if allowed_domains is None:
            allowed_domains = {"mitcfu.dk", "dbc.dk"}
        self.allowed_domains = allowed_domains

    @staticmethod
    def extract_metadata(JED_dict: dict) -> dict:
        try:
            title = JED_dict.get("titles", {}).get("main", [None])[0]
            material_type = JED_dict.get("materialTypes", [{}])[0].get("general", {}).get("display")
            publication_date = (
                JED_dict.get("manifestations", {})
                .get("all", [{}])[0]
                .get("edition", {})
                .get("publicationDateForRanking")
            )
            persons = JED_dict.get("manifestations", {}).get("all", [{}])[0].get("contributors", {}).get("persons", [])
            person_names = set()
            for person in persons:
                if person.get("firstName") or person.get("lastName"):
                    person_names.add(f"{person.get('firstName', '')} {person.get('lastName', '')}")

            metadata_dict = {
                "mainTitle": title,
                "materialTypes": material_type,
                "publicationDateForRanking": publication_date,
                "contributors": sorted(person_names),
            }

            return metadata_dict

        except Exception as e:
            logger.warning(f"Metadata extraction failed: {e}")
            return {}

    def is_safe_pdf_url(self, url: str) -> bool:
        parsed_url = urlparse(url)
        if (
            parsed_url.scheme == "https"
            and parsed_url.path.endswith(".pdf")
            and parsed_url.hostname in self.allowed_domains
        ):
            return True
        else:
            return False

    def _load_pdf_from_url(self, url) -> list:
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "")
            if "pdf" not in content_type:
                logger.info(
                    f"Rejected {url} since Content-Type in response.headers does not contain 'pdf'. Actual type: {content_type}"
                )
                return []

            return _load_pdf(io.BytesIO(response.content), source=url)

        except Exception as e:
            logger.info(f"Failed to load from {url}: {e}")
            return []

    def _load_pdf_from_path(self, path) -> list:
        try:
            return _load_pdf(path, source=path)

        except Exception as e:
            logger.info(f"Failed to load from {path}: {e}")
            return []

    def _load_txt_from_path(self, path) -> list:
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
            return [Document(page_content=text, metadata={"source": str(path)})]

        except Exception as e:
            logger.info(f"Failed to load from {path}: {e}")
            return []

    def _load_JED_from_path(self, JED_path) -> list:
        try:
            filename = os.path.basename(JED_path)
            filename_without_json = os.path.splitext(filename)[0]

            with open(JED_path, encoding="utf-8") as f:
                JED_dict = json.load(f)[filename_without_json]

            # The abstract is a list of strings, which is joined into the text to be embedded.
            page_content = " ".join(JED_dict["abstract"])

            metadata = self.extract_metadata(JED_dict)
            metadata["source"] = f"https://mitcfu.dk/MaterialeInfo/?faust={filename_without_json}"

            return [Document(page_content=page_content, metadata=metadata)]

        except Exception as e:
            logger.info(f"Failed to load from {JED_path}: {e}")
            return []

    def _load_generic_from_path(self, path) -> list:
        try:
            loader = UnstructuredLoader(file_path=path)
            documents = loader.load()
            return documents

        except Exception as e:
            logger.info(f"Failed to load from {path}: {e}")
            return []

    # dispatching to URL or PATH
    def dispatch(self, url_or_path: str):
        # if the item is an URL
        if url_or_path.startswith("http"):
            if self.is_safe_pdf_url(url_or_path):
                documents = self._load_pdf_from_url(url_or_path)
                return documents
            else:
                return []

        # if the item is a path, we check if it is a pdf, txt, or json. If none of these, we use the unstructured/generic loader.
        elif os.path.exists(url_or_path):
            if url_or_path.lower().endswith(".pdf"):
                return self._load_pdf_from_path(url_or_path)
            elif url_or_path.lower().endswith(".txt"):
                return self._load_txt_from_path(url_or_path)
            elif url_or_path.lower().endswith(".json"):
                return self._load_JED_from_path(url_or_path)
            else:
                return self._load_generic_from_path(url_or_path)

        else:
            logger.info(f"Invalid or missing URL/path: {url_or_path}")
            return []

    def parse_all(self, urls_or_paths_list: list[str]):
        all_docs = []
        for url_or_path in urls_or_paths_list:
            docs = self.dispatch(url_or_path)
            all_docs.extend(docs)
        return all_docs


# example usage. Give a list of urls or paths and use the GenericParser to get a list of Document objects.
# Document objects can be used for embedding and reference purposes in RAG solutions.
"""
if __name__ == "__main__":
    inputs = [
        "https://mitcfu.dk/pv/TV0000129447.pdf",
        "https://mitcfu.dk/pv/TV0000129500.pdf",
        "./TV0000129447.pdf",
        "facebok.com/definetely-not-a-phishing-link",
        "./TV0000129447.json",
    ]

    generic_parser = GenericParser()
    all_documents = generic_parser.parse_all(inputs)
"""
