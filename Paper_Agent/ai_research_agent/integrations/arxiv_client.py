from __future__ import annotations

import logging
from datetime import datetime
from typing import Final
from urllib.parse import urlparse
from xml.etree import ElementTree

import requests

from ai_research_agent.models.paper import Paper
from config import AppConfig

LOGGER = logging.getLogger(__name__)


class ArxivClient:
    BASE_URL: Final[str] = "https://export.arxiv.org/api/query"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.source_name = "arXiv"

    def search(self, query: str, days: int, max_results: int) -> list[Paper]:
        params = {
            "search_query": self._build_search_query(query),
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        headers = {"User-Agent": self.config.user_agent}
        try:
            response = requests.get(
                self.BASE_URL,
                params=params,
                headers=headers,
                timeout=self.config.search_timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException:
            LOGGER.exception("arXiv search failed for query '%s'.", query)
            return []
        return self._parse_feed(response.text)

    def _build_search_query(self, query: str) -> str:
        category_query = " OR ".join(f"cat:{category}" for category in self.config.arxiv_categories)
        cleaned_query = query.strip()
        if not cleaned_query or cleaned_query.lower() == self.config.default_topic.lower():
            return f"({category_query})"

        segments = [segment.strip() for segment in cleaned_query.split(",") if segment.strip()]
        if not segments:
            segments = [cleaned_query]
        topic_query = " OR ".join(f'all:"{segment}"' for segment in segments)
        return f"({topic_query}) AND ({category_query})"

    def _parse_feed(self, xml_text: str) -> list[Paper]:
        namespace = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }
        root = ElementTree.fromstring(xml_text)
        papers: list[Paper] = []
        for entry in root.findall("atom:entry", namespace):
            identifier_url = entry.findtext("atom:id", default="", namespaces=namespace).strip()
            published_text = entry.findtext("atom:published", default="", namespaces=namespace).strip()
            published_date = (
                datetime.fromisoformat(published_text.replace("Z", "+00:00")).date()
                if published_text
                else None
            )
            authors = [
                author.findtext("atom:name", default="", namespaces=namespace).strip()
                for author in entry.findall("atom:author", namespace)
                if author.findtext("atom:name", default="", namespaces=namespace).strip()
            ]
            pdf_url = None
            for link in entry.findall("atom:link", namespace):
                link_type = link.attrib.get("type", "")
                link_title = link.attrib.get("title", "")
                if link_type == "application/pdf" or link_title.lower() == "pdf":
                    pdf_url = link.attrib.get("href")
                    break

            category = entry.find("arxiv:primary_category", namespace)
            metadata: dict[str, str] = {}
            if category is not None:
                metadata["primary_category"] = category.attrib.get("term", "")

            comment = entry.findtext("arxiv:comment", default="", namespaces=namespace).strip()
            if comment:
                metadata["comment"] = comment

            paper_id = self._extract_arxiv_id(identifier_url)
            papers.append(
                Paper(
                    id=f"arxiv:{paper_id}",
                    source=self.source_name,
                    title=self._clean_text(entry.findtext("atom:title", default="", namespaces=namespace)),
                    abstract=self._clean_text(entry.findtext("atom:summary", default="", namespaces=namespace)),
                    authors=authors,
                    published_date=published_date,
                    url=identifier_url,
                    pdf_url=pdf_url,
                    topics=[metadata["primary_category"]] if metadata.get("primary_category") else [],
                    metadata=metadata,
                )
            )
        return papers

    @staticmethod
    def _extract_arxiv_id(identifier_url: str) -> str:
        path = urlparse(identifier_url).path
        return path.rsplit("/", maxsplit=1)[-1] or identifier_url

    @staticmethod
    def _clean_text(value: str) -> str:
        return " ".join(value.split())

