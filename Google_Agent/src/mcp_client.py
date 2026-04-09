"""MCP client wrapper used by the agent orchestrator."""

from collections.abc import Iterable
from typing import Any
import asyncio
import json
import logging
import os
import re
import shlex
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx

from src.config import AppConfig
from src.utils.redaction import (
    redact_exception_message,
    redact_string,
)


logger = logging.getLogger(__name__)
_URL_RE = re.compile(r"https?://[^\s<>()\"']+")
_TAVILY_TOOL_ALIASES = {
    "tavily-search": ("tavily_search",),
    "tavily-extract": ("tavily_extract",),
}


def _split_command(command: str) -> tuple[str, list[str]]:
    parts = shlex.split(command, posix=os.name != "nt")
    if not parts:
        raise ValueError("MCP server command is empty.")
    return parts[0], parts[1:]


def _decode_jsonish_string(value: str) -> Any:
    stripped = (value or "").strip()
    if not stripped:
        return ""
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value
    return value


def _get_attr_value(value: Any, *names: str) -> Any:
    for name in names:
        candidate = getattr(value, name, None)
        if candidate is not None:
            return candidate
    return None


def _coerce_content_item(item: Any) -> Any:
    """Convert an MCP content block into a JSON-serializable value."""

    if item is None or isinstance(item, (dict, list, str, int, float, bool)):
        return item

    if hasattr(item, "model_dump"):
        payload = item.model_dump(mode="json")
        if isinstance(payload, str):
            return _decode_jsonish_string(payload)
        return payload

    text_value = _get_attr_value(item, "text")
    if text_value is not None:
        return {
            "type": _get_attr_value(item, "type") or "text",
            "text": text_value,
        }

    json_value = _get_attr_value(item, "json")
    if json_value is not None:
        return {
            "type": _get_attr_value(item, "type") or "json",
            "json": _coerce_tool_payload(json_value),
        }

    data_value = _get_attr_value(item, "data")
    if data_value is not None:
        return {
            "type": _get_attr_value(item, "type") or "data",
            "data": _coerce_tool_payload(data_value),
        }

    return _decode_jsonish_string(str(item))


def _coerce_tool_payload(raw_result: Any) -> Any:
    """Best-effort conversion of MCP tool results into plain Python objects."""

    if raw_result is None or isinstance(raw_result, (dict, list, str, int, float, bool)):
        return raw_result

    structured_content = _get_attr_value(raw_result, "structuredContent", "structured_content")
    content = _get_attr_value(raw_result, "content")
    if structured_content is not None or content is not None:
        payload: dict[str, Any] = {}
        if structured_content is not None:
            payload["structuredContent"] = _coerce_tool_payload(structured_content)
        if content is not None:
            payload["content"] = [_coerce_content_item(item) for item in content]

        is_error = _get_attr_value(raw_result, "isError", "is_error")
        if is_error is not None:
            payload["isError"] = is_error
        return payload

    if hasattr(raw_result, "model_dump"):
        payload = raw_result.model_dump(mode="json")
        if isinstance(payload, str):
            return _decode_jsonish_string(payload)
        return payload

    return _decode_jsonish_string(str(raw_result))


class MCPToolClient:
    """MCP client supporting remote Tavily MCP and local stdio MCP servers."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._tavily_tool_names_cache: list[str] | None = None

    def _known_secrets(self) -> list[str | None]:
        return [self.config.tavily_mcp_auth_token]

    def discover_tavily_tools(self) -> list[str]:
        """Discover available Tavily MCP tool names and cache them per client instance."""

        if self._tavily_tool_names_cache is not None:
            return self._tavily_tool_names_cache.copy()

        tool_names = asyncio.run(
            self._list_tools(
                server_url=self._get_tavily_server_url(),
                server_command=self.config.search_mcp_server_command,
                tool_role="tavily",
            )
        )
        tool_names = sorted(dict.fromkeys(tool_names))
        self._tavily_tool_names_cache = tool_names
        logger.info(
            "Discovered Tavily MCP tools: %s",
            ", ".join(tool_names) if tool_names else "(none)",
        )
        return tool_names.copy()

    def _resolve_tavily_tool_name(self, configured_name: str, *, tool_role: str) -> str:
        """Resolve a configured Tavily tool name against discovered server tools."""

        available_tools = self.discover_tavily_tools()
        if configured_name in available_tools:
            return configured_name

        alias_matches = [
            alias_name
            for alias_name in _TAVILY_TOOL_ALIASES.get(configured_name, ())
            if alias_name in available_tools
        ]
        if len(alias_matches) == 1:
            resolved_name = alias_matches[0]
            logger.info(
                "Resolved configured Tavily %s tool '%s' to discovered tool '%s'.",
                tool_role,
                configured_name,
                resolved_name,
            )
            return resolved_name

        available_list = ", ".join(available_tools) if available_tools else "(none)"
        raise RuntimeError(
            f"Configured {tool_role} tool '{configured_name}' not found. "
            f"Available tools: {available_list}"
        )

    def call_search_tool(self, query: str, num_results: int) -> Any:
        """Invoke the configured search MCP tool and return normalized payload data."""

        tool_name = self._resolve_tavily_tool_name(
            self.config.search_tool_name,
            tool_role="search",
        )
        arguments = {
            "query": query,
            "max_results": num_results,
            "search_depth": "basic",
        }
        return asyncio.run(
            self._call_tool(
                server_url=self._get_tavily_server_url(),
                server_command=self.config.search_mcp_server_command,
                tool_name=tool_name,
                arguments=arguments,
                tool_role="search",
            )
        )

    def call_extract_tool(self, urls: str | list[str], *, query: str | None = None) -> Any:
        """Invoke the configured Tavily extract tool and return normalized payload data."""

        tool_name = self._resolve_tavily_tool_name(
            self.config.extract_tool_name,
            tool_role="extract",
        )
        url_list = [urls] if isinstance(urls, str) else urls
        arguments: dict[str, Any] = {
            "urls": url_list,
            "format": "text",
            "extract_depth": "basic",
        }
        if query:
            arguments["query"] = query
            arguments["chunks_per_source"] = 4
        return asyncio.run(
            self._call_tool(
                server_url=self._get_tavily_server_url(),
                server_command=self.config.search_mcp_server_command,
                tool_name=tool_name,
                arguments=arguments,
                tool_role="extract",
            )
        )

    def call_email_tool(self, recipient_email: str, subject: str, body: str) -> Any:
        """Invoke the configured email MCP tool and return normalized payload data."""

        arguments = {"to": recipient_email, "subject": subject, "body": body}
        return asyncio.run(
            self._call_tool(
                server_url=None,
                server_command=self.config.email_mcp_server_command,
                tool_name=self.config.email_tool_name,
                arguments=arguments,
                tool_role="email",
            )
        )

    async def _call_tool(
        self,
        *,
        server_url: str | None,
        server_command: str | None,
        tool_name: str,
        arguments: dict[str, Any],
        tool_role: str,
    ) -> Any:
        if server_url:
            return await self._call_remote_tool(
                server_url=server_url,
                tool_name=tool_name,
                arguments=arguments,
                tool_role=tool_role,
            )

        if not server_command:
            if tool_role in {"search", "extract"}:
                env_name = "TAVILY_MCP_SERVER_URL"
            else:
                env_name = "EMAIL_MCP_SERVER_COMMAND"
            raise RuntimeError(
                f"{tool_role.capitalize()} MCP transport is not configured. Set {env_name}."
            )

        return await self._call_stdio_tool(
            server_command=server_command,
            tool_name=tool_name,
            arguments=arguments,
            tool_role=tool_role,
        )

    async def _list_tools(
        self,
        *,
        server_url: str | None,
        server_command: str | None,
        tool_role: str,
    ) -> list[str]:
        if server_url:
            return await self._list_remote_tools(server_url=server_url, tool_role=tool_role)

        if not server_command:
            raise RuntimeError("Tavily MCP transport is not configured. Set TAVILY_MCP_SERVER_URL.")

        return await self._list_stdio_tools(server_command=server_command, tool_role=tool_role)

    async def _list_remote_tools(self, *, server_url: str, tool_role: str) -> list[str]:
        try:
            from mcp import ClientSession
            from mcp.client.streamable_http import streamable_http_client
        except Exception as exc:
            raise RuntimeError(
                "The MCP Python SDK with streamable HTTP support is required for remote Tavily MCP calls."
            ) from exc

        timeout = httpx.Timeout(self.config.request_timeout_seconds)
        logger.debug(
            "Listing remote MCP %s tools via %s",
            tool_role,
            redact_string(server_url, secrets=self._known_secrets()),
        )

        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as http_client:
                async with streamable_http_client(server_url, http_client=http_client) as (
                    read_stream,
                    write_stream,
                    _,
                ):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        return _coerce_tool_names(await session.list_tools())
        except Exception as exc:
            sanitized_message = redact_exception_message(exc, secrets=self._known_secrets())
            raise RuntimeError(
                f"Remote MCP {tool_role} tool discovery failed: {sanitized_message}"
            ) from None

    async def _list_stdio_tools(self, *, server_command: str, tool_role: str) -> list[str]:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except Exception as exc:
            raise RuntimeError(
                "The MCP Python SDK is required to call MCP tools. Install dependencies from requirements.txt."
            ) from exc

        command, args = _split_command(server_command)
        server_params = StdioServerParameters(command=command, args=args)
        logger.debug("Listing MCP %s tools via %s", tool_role, command)

        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                return _coerce_tool_names(await session.list_tools())

    async def _call_remote_tool(
        self,
        *,
        server_url: str,
        tool_name: str,
        arguments: dict[str, Any],
        tool_role: str,
    ) -> Any:
        try:
            from mcp import ClientSession
            from mcp.client.streamable_http import streamable_http_client
        except Exception as exc:
            raise RuntimeError(
                "The MCP Python SDK with streamable HTTP support is required for remote Tavily MCP calls."
            ) from exc

        timeout = httpx.Timeout(self.config.request_timeout_seconds)
        logger.info(
            "Calling remote MCP %s tool '%s' via %s",
            tool_role,
            tool_name,
            redact_string(server_url, secrets=self._known_secrets()),
        )

        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as http_client:
                async with streamable_http_client(server_url, http_client=http_client) as (
                    read_stream,
                    write_stream,
                    _,
                ):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        tool_result = await session.call_tool(tool_name, arguments)
                        return _coerce_tool_payload(tool_result)
        except Exception as exc:
            sanitized_message = redact_exception_message(exc, secrets=self._known_secrets())
            raise RuntimeError(
                f"Remote MCP {tool_role} tool '{tool_name}' call failed: {sanitized_message}"
            ) from None

    async def _call_stdio_tool(
        self,
        *,
        server_command: str,
        tool_name: str,
        arguments: dict[str, Any],
        tool_role: str,
    ) -> Any:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except Exception as exc:
            raise RuntimeError(
                "The MCP Python SDK is required to call MCP tools. Install dependencies from requirements.txt."
            ) from exc

        command, args = _split_command(server_command)
        server_params = StdioServerParameters(command=command, args=args)
        logger.info("Calling MCP %s tool '%s' via %s", tool_role, tool_name, command)

        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tool_result = await session.call_tool(tool_name, arguments)
                return _coerce_tool_payload(tool_result)

    def _get_tavily_server_url(self) -> str | None:
        """Build a Tavily remote MCP URL, optionally injecting the API key."""

        server_url = self.config.tavily_mcp_server_url
        auth_token = self.config.tavily_mcp_auth_token

        if not server_url and auth_token:
            server_url = "https://mcp.tavily.com/mcp/"

        if not server_url:
            return None

        if not auth_token:
            return server_url

        parsed = urlparse(server_url)
        query_items = dict(parse_qsl(parsed.query, keep_blank_values=True))
        query_items.setdefault("tavilyApiKey", auth_token)
        updated_query = urlencode(query_items)
        return urlunparse(parsed._replace(query=updated_query))


def extract_urls_from_text(payload: str) -> list[str]:
    """Extract candidate URLs from a plain-text MCP tool response."""

    return _URL_RE.findall(payload or "")


def _iter_tool_items(raw_tools: Any) -> Iterable[Any]:
    if raw_tools is None:
        return []
    if isinstance(raw_tools, list):
        return raw_tools
    if isinstance(raw_tools, dict):
        for key in ("tools", "items", "data"):
            value = raw_tools.get(key)
            if isinstance(value, list):
                return value
        return []

    tools_attr = _get_attr_value(raw_tools, "tools")
    if tools_attr is not None:
        return _iter_tool_items(tools_attr)

    if hasattr(raw_tools, "model_dump"):
        return _iter_tool_items(raw_tools.model_dump(mode="json"))

    return []


def _coerce_tool_names(raw_tools: Any) -> list[str]:
    """Convert a list-tools response into a sorted list of unique tool names."""

    tool_names: list[str] = []
    seen_names: set[str] = set()
    for item in _iter_tool_items(raw_tools):
        if isinstance(item, str):
            name = item.strip()
        elif isinstance(item, dict):
            name = str(item.get("name") or "").strip()
        else:
            name = str(_get_attr_value(item, "name") or "").strip()

        if not name or name in seen_names:
            continue
        seen_names.add(name)
        tool_names.append(name)

    return sorted(tool_names)
