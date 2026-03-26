from __future__ import annotations

import html
import smtplib
import uuid
from datetime import datetime
from email.message import EmailMessage
from typing import Any

import httpx
from bs4 import BeautifulSoup
from langchain_community.utilities import SerpAPIWrapper
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from .config import Settings
from .models import (
    AgentState,
    DigestDraft,
    EmailDispatchResult,
    EmailPayload,
    SearchResult,
    SourceDocument,
)


GAME_SPEC = {
    "goals": [
        "Search Google for the latest AI advancements.",
        "Summarize the key developments with sources.",
        "Send the summary by email to the configured recipient.",
    ],
    "actions": [
        "Search Google",
        "Fetch source context",
        "Summarize developments",
        "Render email",
        "Send email",
    ],
    "memory": {
        "type": "episodic",
        "persistence": "none",
        "scope": "single triggered run",
    },
    "environment": {
        "search": "Google via SerpAPI",
        "web": "HTTP source fetches",
        "llm": "OpenAI-compatible chat model via LangChain",
        "email": "SMTP",
    },
}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def _truncate(text: str, limit: int = 2400) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[:limit].rstrip() + "..."


def _citation_text(source_numbers: list[int], sources: list[SourceDocument]) -> str:
    valid_numbers: list[int] = []
    source_map = {source.number: source for source in sources}
    for number in source_numbers:
        if number in source_map and number not in valid_numbers:
            valid_numbers.append(number)

    if not valid_numbers:
        return "Sources: none listed"

    labels = ", ".join(f"[{number}]" for number in valid_numbers)
    return f"Sources: {labels}"


def _render_text_email(
    digest: DigestDraft,
    sources: list[SourceDocument],
    query: str,
) -> str:
    lines = [
        digest.subject,
        "",
        f"Query: {query}",
        f"Generated: {_now_iso()}",
        "",
        digest.intro,
        "",
        "Highlights",
        "==========",
    ]

    for index, highlight in enumerate(digest.highlights, start=1):
        lines.append(f"{index}. {highlight.headline}")
        lines.append(highlight.summary)
        lines.append(_citation_text(highlight.source_numbers, sources))
        lines.append("")

    lines.extend(["Sources", "======="])
    for source in sources:
        publisher_suffix = f" ({source.publisher})" if source.publisher else ""
        lines.append(f"[{source.number}] {source.title}{publisher_suffix}")
        lines.append(source.url)
        lines.append("")

    return "\n".join(lines).strip()


def _render_html_email(
    digest: DigestDraft,
    sources: list[SourceDocument],
    query: str,
) -> str:
    highlight_items = []
    for highlight in digest.highlights:
        citations = html.escape(_citation_text(highlight.source_numbers, sources))
        headline = html.escape(highlight.headline)
        summary = html.escape(highlight.summary)
        highlight_items.append(
            "<li>"
            f"<strong>{headline}</strong><br />"
            f"{summary}<br />"
            f"<span style='color:#555;'>{citations}</span>"
            "</li>"
        )

    source_items = []
    for source in sources:
        title = html.escape(source.title)
        url = html.escape(source.url, quote=True)
        publisher = (
            f" ({html.escape(source.publisher)})" if source.publisher else ""
        )
        source_items.append(
            "<li>"
            f"[{source.number}] <a href='{url}'>{title}</a>{publisher}"
            "</li>"
        )

    subject = html.escape(digest.subject)
    query_text = html.escape(query)
    generated_at = html.escape(_now_iso())
    intro = html.escape(digest.intro)

    return f"""<!DOCTYPE html>
<html lang="en">
  <body style="font-family:Arial, sans-serif; color:#222; line-height:1.5;">
    <h2>{subject}</h2>
    <p style="color:#555;">Query: {query_text}<br />Generated: {generated_at}</p>
    <p>{intro}</p>
    <h3>Highlights</h3>
    <ol>
      {''.join(highlight_items)}
    </ol>
    <h3>Sources</h3>
    <ul>
      {''.join(source_items)}
    </ul>
  </body>
</html>"""


def _fetch_excerpt(client: httpx.Client, url: str, fallback: str) -> str:
    try:
        response = client.get(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36"
                )
            },
        )
        response.raise_for_status()
    except Exception:
        return _truncate(fallback, 1200)

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "img"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    if not text:
        return _truncate(fallback, 1200)
    return _truncate(text, 2400)


def _search_google(query: str, max_results: int, api_key: str) -> list[SearchResult]:
    search = SerpAPIWrapper(
        serpapi_api_key=api_key,
        params={
            "engine": "google",
            "google_domain": "google.com",
            "gl": "us",
            "hl": "en",
            "tbs": "qdr:w",
            "num": str(max_results),
        },
    )
    raw_results = search.results(query)
    organic_results = raw_results.get("organic_results", [])

    seen_urls: set[str] = set()
    results: list[SearchResult] = []
    for item in organic_results:
        url = item.get("link")
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        results.append(
            SearchResult(
                title=item.get("title", "Untitled result"),
                url=url,
                snippet=item.get("snippet", "") or "",
                publisher=item.get("source", "") or "",
                position=item.get("position"),
                date=item.get("date"),
            )
        )
        if len(results) >= max_results:
            break

    if not results:
        raise ValueError(f"No Google results found for query: {query}")
    return results


def _build_summarizer(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0,
    )


def build_graph(settings: Settings):
    summarizer = _build_summarizer(settings).with_structured_output(DigestDraft)

    def initialize_game_context(state: AgentState) -> dict[str, Any]:
        return {
            "run_id": str(uuid.uuid4()),
            "triggered_at": _now_iso(),
            "game": GAME_SPEC,
            "query": state.get("query") or settings.default_query,
            "max_results": state.get("max_results") or settings.default_max_results,
            "recipient": settings.resolve_recipient(state.get("recipient")),
            "dry_run": bool(state.get("dry_run", False)),
            "trigger_source": state.get("trigger_source", "cli"),
        }

    def search_google(state: AgentState) -> dict[str, Any]:
        results = _search_google(
            query=state["query"],
            max_results=int(state["max_results"]),
            api_key=settings.serpapi_api_key,
        )
        return {"search_results": results}

    def fetch_source_context(state: AgentState) -> dict[str, Any]:
        documents: list[SourceDocument] = []
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            for number, result in enumerate(state["search_results"], start=1):
                excerpt = _fetch_excerpt(client, result.url, result.snippet)
                documents.append(
                    SourceDocument(
                        number=number,
                        title=result.title,
                        url=result.url,
                        publisher=result.publisher,
                        snippet=result.snippet,
                        excerpt=excerpt,
                    )
                )
        return {"source_documents": documents}

    def summarize_updates(state: AgentState) -> dict[str, Any]:
        source_blocks = []
        for source in state["source_documents"]:
            source_blocks.append(
                "\n".join(
                    [
                        f"Source [{source.number}]",
                        f"Title: {source.title}",
                        f"Publisher: {source.publisher}",
                        f"URL: {source.url}",
                        f"Snippet: {source.snippet}",
                        f"Excerpt: {source.excerpt}",
                    ]
                )
            )

        system_prompt = (
            "You are an AI research briefing assistant. "
            "Use only the supplied sources. "
            "Focus on concrete, recent AI developments. "
            "Merge duplicate coverage into a single highlight. "
            "Keep the digest concise and email-friendly."
        )
        human_prompt = "\n\n".join(
            [
                f"Query: {state['query']}",
                "Create an email digest with:",
                "- a clear subject line",
                "- a short intro paragraph",
                "- 4 to 6 highlights",
                "- each highlight grounded in source numbers",
                "- no invented claims",
                "",
                "Source material:",
                *source_blocks,
            ]
        )

        digest = summarizer.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ]
        )
        return {"digest_draft": digest}

    def render_email(state: AgentState) -> dict[str, Any]:
        digest = state["digest_draft"]
        sources = state["source_documents"]
        payload = EmailPayload(
            subject=digest.subject,
            text_body=_render_text_email(digest, sources, state["query"]),
            html_body=_render_html_email(digest, sources, state["query"]),
        )
        return {"email_payload": payload}

    def dispatch_email(state: AgentState) -> dict[str, Any]:
        payload = state["email_payload"]
        recipient = state.get("recipient")
        dry_run = bool(state.get("dry_run", False))

        if dry_run:
            return {
                "email_result": EmailDispatchResult(
                    delivered=False,
                    dry_run=True,
                    recipient=recipient,
                )
            }

        settings.validate_email_settings(recipient)
        if recipient is None:
            raise ValueError("Recipient resolution failed before email dispatch.")

        message = EmailMessage()
        message["Subject"] = payload.subject
        message["From"] = settings.smtp_from_email
        message["To"] = recipient
        message.set_content(payload.text_body)
        message.add_alternative(payload.html_body, subtype="html")

        if settings.smtp_use_ssl:
            smtp_client: smtplib.SMTP = smtplib.SMTP_SSL(
                settings.smtp_host,
                settings.smtp_port,
            )
        else:
            smtp_client = smtplib.SMTP(settings.smtp_host, settings.smtp_port)

        try:
            smtp_client.ehlo()
            if settings.smtp_use_tls and not settings.smtp_use_ssl:
                smtp_client.starttls()
                smtp_client.ehlo()
            if settings.smtp_username:
                smtp_client.login(settings.smtp_username, settings.smtp_password or "")
            smtp_client.send_message(message)
        finally:
            smtp_client.quit()

        return {
            "email_result": EmailDispatchResult(
                delivered=True,
                dry_run=False,
                recipient=recipient,
            )
        }

    builder = StateGraph(AgentState)
    builder.add_node("initialize_game_context", initialize_game_context)
    builder.add_node("search_google", search_google)
    builder.add_node("fetch_source_context", fetch_source_context)
    builder.add_node("summarize_updates", summarize_updates)
    builder.add_node("render_email", render_email)
    builder.add_node("dispatch_email", dispatch_email)

    builder.add_edge(START, "initialize_game_context")
    builder.add_edge("initialize_game_context", "search_google")
    builder.add_edge("search_google", "fetch_source_context")
    builder.add_edge("fetch_source_context", "summarize_updates")
    builder.add_edge("summarize_updates", "render_email")
    builder.add_edge("render_email", "dispatch_email")
    builder.add_edge("dispatch_email", END)

    return builder.compile()


def run_agent(
    settings: Settings,
    *,
    query: str | None = None,
    max_results: int | None = None,
    recipient: str | None = None,
    dry_run: bool = False,
    trigger_source: str = "cli",
) -> AgentState:
    graph = build_graph(settings)
    initial_state: AgentState = {
        "query": query or settings.default_query,
        "max_results": max_results or settings.default_max_results,
        "recipient": recipient,
        "dry_run": dry_run,
        "trigger_source": trigger_source,
    }
    return graph.invoke(initial_state)
