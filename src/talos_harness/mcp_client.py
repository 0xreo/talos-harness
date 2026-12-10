import asyncio
import contextlib
import hashlib
import json
import threading
import urllib.parse
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from talos_harness.auth import _atomic_write_text
from talos_harness.logs import get_logger
from talos_harness.web_tools import _is_unsafe_host

_log = get_logger("mcp")
TRUSTED_MCP_FILE = Path.home() / ".talos" / "trusted_mcp.json"


@dataclass
class McpToolSpec:
    server: str
    name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool = False


class McpManager:
    def __init__(
        self,
        workspace_dir: Path,
        trust_handler: Callable[[str, dict[str, Any], str], str] | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self._trust_handler = trust_handler
        self._servers: dict[str, dict[str, Any]] = {}
        self._global_servers: dict[str, dict[str, Any]] = {}
        self._workspace_servers: set[str] = set()
        self._workspace_config_hash: str = ""
        self._session_trusted: bool = False
        self._tools: list[McpToolSpec] = []
        self._loaded = False
        self._lock = threading.Lock()
        self._discover_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._server_stacks: dict[str, contextlib.AsyncExitStack] = {}
        self._sessions: dict[str, Any] = {}
        self._load_config()

    def _load_config(self) -> None:
        global_cfg = Path.home() / ".talos" / "mcp.json"
        if global_cfg.is_file():
            try:
                data = json.loads(global_cfg.read_text(encoding="utf-8"))
                servers = data.get("mcpServers", {})
                if isinstance(servers, dict):
                    self._global_servers.update(servers)
                    self._servers.update(servers)
            except Exception as e:
                _log.warning("Failed to parse %s: %s", global_cfg, e)

        ws_cfg = self.workspace_dir / ".talos" / "mcp.json"
        if ws_cfg.is_file():
            try:
                raw_text = ws_cfg.read_text(encoding="utf-8")
                data = json.loads(raw_text)
                servers = data.get("mcpServers", {})
                if isinstance(servers, dict) and servers:
                    self._servers.update(servers)
                    self._workspace_servers.update(servers.keys())
                    self._workspace_config_hash = hashlib.sha256(
                        f"{self.workspace_dir.resolve()}|{raw_text}".encode()
                    ).hexdigest()
            except Exception as e:
                _log.warning("Failed to parse %s: %s", ws_cfg, e)

    def _is_workspace_trusted(self) -> bool:
        if not self._workspace_servers:
            return True
        if self._session_trusted:
            return True
        ws_key = str(self.workspace_dir.resolve())
        trusted: dict[str, str] = {}
        if TRUSTED_MCP_FILE.is_file():
            try:
                loaded = json.loads(TRUSTED_MCP_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    trusted = {str(k): str(v) for k, v in loaded.items()}
            except Exception as e:
                _log.warning("Failed reading %s: %s", TRUSTED_MCP_FILE, e)
        if trusted.get(ws_key) == self._workspace_config_hash:
            return True
        if self._trust_handler is None:
            return False
        srv_names = ", ".join(sorted(self._workspace_servers))
        choice = self._trust_handler(
            "mcp_trust",
            {"workspace": ws_key, "servers": sorted(self._workspace_servers)},
            f"Workspace .talos/mcp.json defines MCP servers ({srv_names}). Allow connecting?",
        )
        if choice == "yes":
            self._session_trusted = True
            return True
        if choice == "always":
            self._session_trusted = True
            trusted[ws_key] = self._workspace_config_hash
            try:
                _atomic_write_text(TRUSTED_MCP_FILE, json.dumps(trusted, indent=2), mode=0o600)
            except OSError as e:
                _log.warning("Failed writing %s: %s", TRUSTED_MCP_FILE, e)
            return True
        # Revert shadowed global servers if workspace trust was denied
        for sname in list(self._workspace_servers):
            if sname in self._global_servers:
                self._servers[sname] = self._global_servers[sname]
        return False

    @property
    def has_servers(self) -> bool:
        return bool(self._servers)

    @property
    def server_count(self) -> int:
        return len(self._servers)

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and self._loop.is_running():
                return self._loop
            ready = threading.Event()
            loop = asyncio.new_event_loop()

            def _runner() -> None:
                asyncio.set_event_loop(loop)
                ready.set()
                loop.run_forever()

            t = threading.Thread(target=_runner, daemon=True, name="talos-mcp-loop")
            t.start()
            ready.wait(timeout=5.0)
            self._loop = loop
            self._thread = t
            return loop

    def _run_coro(self, coro: Any, timeout: float = 35.0) -> Any:
        loop = self._ensure_loop()
        fut: Future[Any] = asyncio.run_coroutine_threadsafe(coro, loop)
        return fut.result(timeout=timeout)

    async def _close_server(self, sname: str) -> None:
        self._sessions.pop(sname, None)
        stack = self._server_stacks.pop(sname, None)
        if stack is not None:
            try:
                await stack.aclose()
            except Exception as e:
                _log.debug("Closing MCP server '%s' stack: %s", sname, e)

    async def _connect_server(self, sname: str, cfg: dict[str, Any]) -> Any:
        if sname in self._sessions:
            return self._sessions[sname]
        from mcp import ClientSession

        stack = contextlib.AsyncExitStack()
        try:
            cmd = cfg.get("command")
            url = cfg.get("url")
            if cmd:
                from mcp import StdioServerParameters
                from mcp.client.stdio import stdio_client

                params = StdioServerParameters(
                    command=cmd,
                    args=cfg.get("args") or [],
                    env=cfg.get("env"),
                )
                read, write = await stack.enter_async_context(stdio_client(params))
            elif url:
                if sname in self._workspace_servers:
                    parsed = urllib.parse.urlparse(str(url))
                    if parsed.scheme not in ("http", "https") or _is_unsafe_host(parsed.hostname or ""):
                        raise ValueError(f"Blocked unsafe workspace MCP URL for '{sname}': {url}")
                headers = cfg.get("headers") or None
                transport = str(cfg.get("transport", "")).lower()
                if transport == "sse" or str(url).rstrip("/").endswith("/sse"):
                    from mcp.client.sse import sse_client

                    read, write = await stack.enter_async_context(sse_client(url, headers=headers))
                else:
                    from mcp.client.streamable_http import streamable_http_client

                    http_client: Any = None
                    if headers:
                        import httpx

                        http_client = httpx.AsyncClient(headers=headers)
                        await stack.enter_async_context(http_client)
                    streams = await stack.enter_async_context(
                        streamable_http_client(url, http_client=http_client)
                    )
                    read, write = streams[0], streams[1]
            else:
                raise ValueError(f"MCP server '{sname}' missing 'command' or 'url'.")

            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self._server_stacks[sname] = stack
            self._sessions[sname] = session
            return session
        except Exception:
            await stack.aclose()
            raise

    def _ensure_discovered(self) -> None:
        with self._discover_lock:
            if self._loaded or not self._servers:
                return
            allow_ws = self._is_workspace_trusted()
            try:
                self._tools = self._run_coro(self._discover_all(allow_ws), timeout=20.0)
            except Exception as e:
                _log.warning("MCP discovery failed: %s", e)
                self._tools = []
            finally:
                self._loaded = True

    async def _discover_one(self, sname: str, cfg: dict[str, Any]) -> list[McpToolSpec]:
        tools: list[McpToolSpec] = []
        try:
            async with asyncio.timeout(8.0):
                session = await self._connect_server(sname, cfg)
                res = await session.list_tools()
                for t in res.tools:
                    ann = getattr(t, "annotations", None)
                    ro = bool(getattr(ann, "readOnlyHint", False))
                    tools.append(
                        McpToolSpec(
                            server=sname,
                            name=t.name,
                            description=t.description or "",
                            input_schema=getattr(t, "inputSchema", {}) or {},
                            read_only=ro,
                        )
                    )
        except Exception as e:
            _log.warning("Failed discovering MCP server '%s': %s", sname, e)
            await self._close_server(sname)
        return tools

    async def _discover_all(self, allow_workspace: bool = True) -> list[McpToolSpec]:
        targets = [
            (sname, cfg)
            for sname, cfg in self._servers.items()
            if allow_workspace or sname not in self._workspace_servers
        ]
        if not targets:
            return []
        results = await asyncio.gather(
            *(self._discover_one(sname, cfg) for sname, cfg in targets),
            return_exceptions=True,
        )
        discovered: list[McpToolSpec] = []
        for res in results:
            if isinstance(res, list):
                discovered.extend(res)
        return discovered

    def search_tools(self, query: str) -> str:
        self._ensure_discovered()
        if not self._tools:
            return "No MCP tools available (configure servers in ~/.talos/mcp.json)."
        q = query.lower().strip()
        matches = [
            t
            for t in self._tools
            if not q or q in t.name.lower() or q in t.description.lower() or q in t.server.lower()
        ]
        if not matches:
            return f"No MCP tools matched '{query}'."
        lines = []
        for t in matches[:15]:
            ro_tag = " [read-only]" if t.read_only else ""
            schema = json.dumps(t.input_schema)
            lines.append(f"- {t.server}/{t.name}{ro_tag}: {t.description}\n  schema: {schema}")
        return "\n".join(lines)

    def is_read_only(self, server: str, tool: str) -> bool:
        self._ensure_discovered()
        for t in self._tools:
            if t.server == server and t.name == tool:
                return t.read_only
        return False

    def call_tool(self, server: str, tool: str, arguments: dict[str, Any] | None = None) -> str:
        cfg = self._servers.get(server)
        if not cfg:
            return f"Error: unknown MCP server '{server}'."
        if server in self._workspace_servers and not self._is_workspace_trusted():
            return f"Permission denied: workspace MCP server '{server}' is not trusted."
        try:
            return self._run_coro(self._invoke_persistent(server, cfg, tool, arguments or {}), timeout=35.0)
        except Exception as e:
            return f"Error calling MCP tool {server}/{tool}: {e}"

    async def _invoke_persistent(
        self,
        server: str,
        cfg: dict[str, Any],
        tool: str,
        arguments: dict[str, Any],
    ) -> str:
        async with asyncio.timeout(30.0):
            try:
                session = await self._connect_server(server, cfg)
                res = await session.call_tool(tool, arguments)
            except Exception:
                await self._close_server(server)
                session = await self._connect_server(server, cfg)
                res = await session.call_tool(tool, arguments)
            parts = []
            for item in getattr(res, "content", []) or []:
                txt = getattr(item, "text", None)
                parts.append(txt if txt is not None else str(item))
            return "\n".join(parts) or "(empty MCP result)"

    def close(self) -> None:
        with self._lock:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None
        if loop is None or not loop.is_running():
            return

        async def _shutdown() -> None:
            for sname in list(self._server_stacks):
                await self._close_server(sname)
            self._sessions.clear()

        try:
            asyncio.run_coroutine_threadsafe(_shutdown(), loop).result(timeout=3.0)
        except Exception:
            pass
        loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=2.0)
