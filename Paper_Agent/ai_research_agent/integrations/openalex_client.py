from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Final

import requests

from ai_research_agent.models.paper import Paper
from config import AppConfig

LOGGER = logging.getLogger(__name__)


class OpenAlexClient:
    BASE_URL: Final[str] = "https://api.openalex.org/works"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.source_name = "OpenAlex"

    def search(self, query: str, days: int, max_results: int) -> list[Paper]:
        current_date = datetime.now(timezone.utc).date()
        since_date = (current_date - timedelta(days=days)).isoformat()
        search_query = query.strip() or "artificial intelligence machine learning"
        params = {
            "search": search_query,
            "per-page": max_results,
            "sort": "publication_date:desc",
            "filter": f"from_publication_date:{since_date},to_publication_date:{current_date.isoformat()}",
        }
        if self.config.openalex_contact_email:
            params["mailto"] = self.config.openalex_contact_email

        headers = {"User-Agent": self.config.user_agent}
        try:
            response = requests.get(
                self.BASE_URL,
                params=params,
                headers=headers,
                timeout=self.config.search_timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException:
            LOGGER.exception("OpenAlex search failed for query '%s'.", query)
            return []

        results = payload.get("results", [])
        return [paper for item in results if (paper := self._normalize_result(item)) is not None]

    def _normalize_result(self, item: dict[str, Any]) -> Paper | None:
        title = str(item.get("title") or "").strip()
        if not title:
            return None

        publication_date_raw = item.get("publication_date")
        published_date = (
            datetime.fromisoformat(publication_date_raw).date()
            if isinstance(publication_date_raw, str) and publication_date_raw
            else None
        )

        authors = []
        for authorship in item.get("authorships", []):
            author_name = (
                authorship.get("author", {}).get("display_name")
                if isinstance(authorship, dict)
                else None
            )
            if author_name:
                authors.append(str(author_name).strip())

        topics = [
            concept.get("display_name", "").strip()
            for concept in item.get("concepts", [])
            if isinstance(concept, dict) and concept.get("display_name")
        ][:5]

        pdf_url = self._extract_pdf_url(item)
        metadata = {
            "doi": str(item.get("doi") or "").strip(),
            "type": str(item.get("type") or "").strip(),
            "cited_by_count": int(item.get("cited_by_count") or 0),
            "publication_date_raw": str(publication_date_raw or "").strip(),
        }
        work_id = str(item.get("id") or "").rsplit("/", maxsplit=1)[-1]
        landing_page = (
            str(item.get("doi") or "").strip()
            or str(item.get("primary_location", {}).get("landing_page_url") or "").strip()
            or str(item.get("id") or "").strip()
        )

        return Paper(
            id=f"openalex:{work_id}",
            source=self.source_name,
            title=title,
            abstract=self._reconstruct_abstract(item.get("abstract_inverted_index") or {}),
            authors=authors,
            published_date=published_date,
            url=landing_page,
            pdf_url=pdf_url,
            topics=topics,
            metadata=metadata,
        )

    @staticmethod
    def _extract_pdf_url(item: dict[str, Any]) -> str | None:
        best_location = item.get("best_oa_location") or item.get("primary_location") or {}
        pdf_url = best_location.get("pdf_url")
        if pdf_url:
            return str(pdf_url).strip()

        for location in item.get("locations", []):
            if isinstance(location, dict) and location.get("pdf_url"):
                return str(location["pdf_url"]).strip()
        return None

    @staticmethod
    def _reconstruct_abstract(inverted_index: dict[str, list[int]]) -> str:
        if not inverted_index:
            return ""

        positions: dict[int, str] = {}
        for word, indices in inverted_index.items():
            for index in indices:
                positions[index] = word
        return " ".join(positions[position] for position in sorted(positions))
