"""A blocking MCP client manager over stdio and streamable HTTP."""

import asyncio
import concurrent.futures
import contextlib
import os
import shlex
import sys
import threading
import urllib.parse
from collections.abc import Callable, Coroutine, Mapping
from datetime import timedelta
from typing import Any, TextIO

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from contracts import ToolInfo, derive_python_name

STARTUP_TIMEOUT = 30.0
_TIMEOUTS = (asyncio.TimeoutError, concurrent.futures.TimeoutError)


class MCPClientError(RuntimeError):
    """A client-side failure talking to an MCP server."""


def split_command(command: str) -> list[str]:
    """Split a command line, swapping python for this interpreter."""
    argv = shlex.split(command)
    if argv and os.path.basename(argv[0]) in ("python", "python3"):
        argv[0] = sys.executable
    return argv


def child_environment() -> dict[str, str]:
    """The parent environment without any API-key variable."""
    return {
        key: value
        for key, value in os.environ.items()
        if "API_KEY" not in key.upper()
    }


class MCPClientManager:
    """A blocking client whose session lives on one daemon thread."""

    def __init__(self, *, timeout: float = 60.0) -> None:
        self._timeout = timeout
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop, name="mcp-client", daemon=True
        )
        self._session: ClientSession | None = None
        self._stack: contextlib.AsyncExitStack | None = None
        self._holder: concurrent.futures.Future[Any] | None = None
        self._holder_done = threading.Event()
        self._cancel_requested = False
        self._error: BaseException | None = None
        self._stop: asyncio.Event | None = None
        self._ready: asyncio.Event | None = None
        self._errlog: TextIO | None = open(  # noqa: SIM115
            os.devnull, "w", encoding="utf-8"
        )
        self._closed = False
        self._thread.start()

    def _run_loop(self) -> None:
        """Run the manager's single asyncio loop until close."""
        asyncio.set_event_loop(self._loop)
        self._stop = asyncio.Event()
        self._ready = asyncio.Event()
        self._loop.run_forever()

    def connect_stdio(self, command: str) -> None:
        """Open a stdio session to a shell command line."""
        self._connect("stdio", command)

    def connect_http(self, url: str) -> None:
        """Open a streamable HTTP session to a URL."""
        self._connect("http", url)

    def list_tools(self) -> list[ToolInfo]:
        """Return the server's tools as typed contracts."""
        session = self._opened_session()
        tools = self._bridge(
            lambda: self._paginate(session.list_tools, "tools"),
            self._timeout,
        )
        return [self._tool_info(tool) for tool in tools]

    def list_resources(self) -> list[Any]:
        """Return the server's resources; servers without any give []."""
        session = self._opened_session()
        try:
            resources = self._bridge(
                lambda: self._paginate(session.list_resources, "resources"),
                self._timeout,
            )
        except Exception:  # noqa: BLE001
            return []
        return list(resources)

    def list_prompts(self) -> list[Any]:
        """Return the server's prompts; servers without any give []."""
        session = self._opened_session()
        try:
            prompts = self._bridge(
                lambda: self._paginate(session.list_prompts, "prompts"),
                self._timeout,
            )
        except Exception:  # noqa: BLE001
            return []
        return list(prompts)

    async def _paginate(
        self,
        method: Callable[[str | None], Coroutine[Any, Any, Any]],
        attr: str,
    ) -> list[Any]:
        """Collect every page of one list, following server cursors.

        A falsy cursor ends the walk; a cursor already requested ends it
        too, so a server echoing its cursor cannot hang the discovery.
        """
        items: list[Any] = []
        seen: set[str] = set()
        cursor: str | None = None
        while True:
            result = await method(cursor)
            items.extend(getattr(result, attr))
            cursor = result.nextCursor
            if not cursor or cursor in seen:
                return items
            seen.add(cursor)

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
        timeout: float | None = None,
    ) -> Any:
        """Call a tool and return the SDK's CallToolResult."""
        session = self._opened_session()
        values = dict(arguments)
        effective = self._timeout if timeout is None else timeout
        result = self._bridge(
            lambda: session.call_tool(
                name,
                values,
                read_timeout_seconds=timedelta(seconds=effective + 2),
            ),
            effective,
        )
        if result.isError:
            raise MCPClientError(f"tool {name} failed: {_first_text(result)}")
        return result

    def close(self) -> None:
        """Tear the session, the loop and the thread down; never raises."""
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(BaseException):
            self._shutdown()
        self._session = None
        self._stack = None

    def _connect(self, kind: str, target: str) -> None:
        """Start the holder coroutine and wait for the session."""
        if self._closed:
            raise MCPClientError("closed")
        if self._session is not None:
            raise MCPClientError("already connected")
        self._error = None
        self._cancel_requested = False
        self._holder_done.clear()
        holder = asyncio.run_coroutine_threadsafe(
            self._open_and_hold(kind, target), self._loop
        )
        self._holder = holder
        ready = asyncio.run_coroutine_threadsafe(
            asyncio.wait_for(self._wait_ready(), STARTUP_TIMEOUT), self._loop
        )
        try:
            ready.result(STARTUP_TIMEOUT + 5)
        except _TIMEOUTS:
            self._loop.call_soon_threadsafe(self._cancel_holder)
            with contextlib.suppress(BaseException):
                self._holder_done.wait(STARTUP_TIMEOUT + 5)
            raise MCPClientError(
                f"cannot connect to {target}: timed out"
                f" after {STARTUP_TIMEOUT} s"
            ) from None
        except BaseException:
            # An interrupt can reach shutdown before a session exists;
            # cancel the holder so the opener unwinds, drop the pending
            # ready waiter, then surface the original exception with its
            # identity intact.
            self._loop.call_soon_threadsafe(self._cancel_holder)
            ready.cancel()
            with contextlib.suppress(BaseException):
                self._holder_done.wait(STARTUP_TIMEOUT + 5)
            raise
        error = self._error
        if error is not None:
            raise MCPClientError(
                f"cannot connect to {target}: {error}"
            ) from error

    def _cancel_holder(self) -> None:
        """Flag the cancellation before delivering it to the holder."""
        self._cancel_requested = True
        holder = self._holder
        if holder is not None:
            holder.cancel()

    def _opened_session(self) -> ClientSession:
        """Return the live session or raise."""
        session = self._session
        if session is None:
            raise MCPClientError("not connected")
        return session

    def _bridge(
        self,
        operation: Callable[[], Coroutine[Any, Any, Any]],
        timeout: float,
    ) -> Any:
        """Run one session operation under inner and outer timeouts."""
        future = asyncio.run_coroutine_threadsafe(
            asyncio.wait_for(operation(), timeout), self._loop
        )
        try:
            return future.result(timeout + 5)
        except _TIMEOUTS:
            future.cancel()
            raise MCPClientError(f"timed out after {timeout} s") from None

    def _tool_info(self, tool: Any) -> ToolInfo:
        """Convert one SDK tool into the typed contract."""
        schema = tool.inputSchema or {"type": "object"}
        properties = schema.get("properties")
        order = tuple(properties) if isinstance(properties, dict) else ()
        return ToolInfo(
            name=tool.name,
            python_name=derive_python_name(tool.name),
            description=tool.description or "",
            input_schema=schema,
            parameter_order=order,
        )

    def _shutdown(self) -> None:
        """Stop the holder, the loop and then the thread."""
        if self._holder is not None:
            if self._session is not None:
                stop = self._stop
                assert stop is not None
                self._loop.call_soon_threadsafe(stop.set)
            else:
                # Interrupted before any session: only cancelling the
                # holder releases the opener waiting on the stop event.
                self._loop.call_soon_threadsafe(self._cancel_holder)
            with contextlib.suppress(BaseException):
                self._holder_done.wait(STARTUP_TIMEOUT + 5)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(STARTUP_TIMEOUT + 5)
        self._loop.close()
        if self._errlog is not None:
            self._errlog.close()
            self._errlog = None

    async def _wait_ready(self) -> None:
        """Wait until the holder opened a session or stored an error."""
        ready = self._ready
        assert ready is not None
        await ready.wait()

    async def _open_and_hold(self, kind: str, target: str) -> None:
        """Open the session and signal when its teardown fully ends."""
        try:
            await self._hold(kind, target)
        finally:
            self._holder_done.set()

    async def _hold(self, kind: str, target: str) -> None:
        """Open the session, then hold it until the stop event fires."""
        self._error = None
        ready = self._ready
        assert ready is not None
        ready.clear()
        try:
            stack, session = await self._open_once(kind, target)
        except BaseException as first:
            if (
                isinstance(first, asyncio.CancelledError)
                and self._cancel_requested
            ):
                raise
            if kind != "http":
                self._error = first
                ready.set()
                return
            # Normalize only the path: a query or fragment must survive
            # the retry untouched, and an existing /mcp path must not
            # gain a second suffix.
            parts = urllib.parse.urlsplit(target)
            path = parts.path.removesuffix("/")
            if not path.endswith("/mcp"):
                path += "/mcp"
            retry = urllib.parse.urlunsplit(
                (parts.scheme, parts.netloc, path, parts.query, parts.fragment)
            )
            if retry == target:
                # The suffix retry would repeat the failed URL, so the
                # first error stands.
                self._error = first
                ready.set()
                return
            try:
                stack, session = await self._open_once(kind, retry)
            except BaseException as exc:
                if (
                    isinstance(exc, asyncio.CancelledError)
                    and self._cancel_requested
                ):
                    raise
                self._error = RuntimeError(f"cannot reach {retry}: {exc}")
                ready.set()
                return
        self._stack = stack
        self._session = session
        ready.set()
        stop = self._stop
        assert stop is not None
        try:
            await stop.wait()
        finally:
            await stack.aclose()

    async def _open_once(
        self, kind: str, target: str
    ) -> tuple[contextlib.AsyncExitStack, ClientSession]:
        """Open transport and session, tearing everything down on failure."""
        stack = contextlib.AsyncExitStack()
        try:
            if kind == "stdio":
                session = await self._enter_stdio(stack, target)
            else:
                session = await self._enter_http(stack, target)
            await session.initialize()
        except BaseException:
            with contextlib.suppress(BaseException):
                await stack.aclose()
            raise
        return stack, session

    async def _enter_stdio(
        self, stack: contextlib.AsyncExitStack, command: str
    ) -> ClientSession:
        """Enter the stdio transport and client session contexts."""
        argv = split_command(command)
        params = StdioServerParameters(
            command=argv[0], args=argv[1:], env=child_environment()
        )
        errlog = self._errlog
        assert errlog is not None
        read, write = await stack.enter_async_context(
            stdio_client(params, errlog=errlog)
        )
        return await self._enter_session(stack, read, write)

    async def _enter_http(
        self, stack: contextlib.AsyncExitStack, url: str
    ) -> ClientSession:
        """Enter the streamable HTTP transport and client session."""
        read, write, _get_session_id = await stack.enter_async_context(
            streamable_http_client(url)
        )
        return await self._enter_session(stack, read, write)

    async def _enter_session(
        self,
        stack: contextlib.AsyncExitStack,
        read: Any,
        write: Any,
    ) -> ClientSession:
        """Enter the client session with a padded read timeout."""
        read_timeout = timedelta(seconds=self._timeout + 2)
        return await stack.enter_async_context(
            ClientSession(read, write, read_timeout_seconds=read_timeout)
        )


def _first_text(result: Any) -> str:
    """Return the first text content of a tool result, if any."""
    for block in result.content or ():
        text = getattr(block, "text", None)
        if text:
            return text
    return ""
