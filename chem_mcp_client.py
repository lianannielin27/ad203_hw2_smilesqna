"""Synchronous client for chem_mcp_server.py, for use inside the agent's blocking chat loop.

Part of Faris Raza's contribution to AD203 Homework 2 (group 2): the second additional feature.

WHY THIS FILE EXISTS
--------------------
The MCP SDK is async (`async with Client(...)`), but Homework2.py is a synchronous `input()` loop.
The naive bridge -- `asyncio.run(...)` per tool call -- would start and kill a server subprocess on
every question, paying a fresh Python interpreter start and RDKit import (seconds) each time.

So this class runs one asyncio event loop on a daemon thread and keeps a single MCP connection open
for the whole session. Tool calls are submitted into that loop with
`asyncio.run_coroutine_threadsafe` and waited on, which makes an async protocol usable from
synchronous code without the caller needing to know it is async.

The subtlety worth naming: the SDK holds the connection open with anyio task groups, whose cancel
scopes belong to the task that entered them. Entering the connection in one task and exiting it
from another raises at teardown. Hence `_serve()` -- one long-lived coroutine enters the connection,
publishes it, waits on a stop event, and exits it in that same task. Individual calls run as
separate tasks on the same loop and only borrow the already-open session.

DEGRADES GRACEFULLY, ON PURPOSE
-------------------------------
Nothing here imports anything outside the standard library at module load: `mcp` is imported inside
`start()`. If the SDK is missing, the server script is absent, or the subprocess fails to come up,
`start()` returns False and sets `.error`, and every `call()` returns a structured failure instead
of raising. The agent's eight required descriptors are computed in-process and never touch this
file, so they keep working no matter what happens here.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sys
import threading
from pathlib import Path

#: The server lives beside this file, so the agent needs no configuration.
DEFAULT_SERVER = str(Path(__file__).resolve().parent / "chem_mcp_server.py")


def _root_cause(exc: BaseException) -> str:
    """Unwrap anyio's nested ExceptionGroups down to the error worth showing a user.

    A server that dies at startup surfaces here as "ExceptionGroup: unhandled errors in a
    TaskGroup (1 sub-exception)", which says nothing. The useful error is inside.
    """
    seen = 0
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions and seen < 10:
        exc, seen = exc.exceptions[0], seen + 1
    return f"{type(exc).__name__}: {exc}"


class ChemMCPClient:
    """One long-lived MCP connection to chem_mcp_server.py, callable from synchronous code."""

    def __init__(self, server_path: str = DEFAULT_SERVER, timeout: float = 60.0):
        self.server_path = server_path
        self.timeout = timeout
        self.tools = []
        self.error = None
        self._loop = None
        self._thread = None
        self._client = None
        self._stop = None
        self._ready = None
        self._started = False

    # ---- lifecycle ---------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self._client is not None and bool(self.tools)

    def start(self) -> bool:
        """Launch the server and open the connection. Idempotent; never raises.

        Returns True if the tools are usable. On False, `.error` says why in words meant for the
        user rather than as a traceback.
        """
        if self._started:
            return self.available
        self._started = True

        try:
            import mcp  # noqa: F401  -- imported here so a missing SDK cannot break the app
        except ImportError as exc:
            self.error = f"the mcp package is not installed in this environment ({exc})"
            return False
        if not Path(self.server_path).exists():
            self.error = f"the server script is missing: {self.server_path}"
            return False

        self._ready = concurrent.futures.Future()
        self._thread = threading.Thread(target=self._run, name="chem-mcp", daemon=True)
        self._thread.start()
        try:
            self.tools = self._ready.result(timeout=self.timeout)
        except concurrent.futures.TimeoutError:
            self.error = f"the server did not respond within {self.timeout:g}s"
            return False
        except BaseException as exc:  # noqa: BLE001 -- includes ExceptionGroup from anyio
            self.error = (f"the server failed to start -- {_root_cause(exc)}"
                          "; its own error, if any, was printed above")
            return False
        return self.available

    def _run(self) -> None:
        """Thread body: own an event loop for the whole session."""
        try:
            asyncio.run(self._serve())
        except BaseException as exc:  # noqa: BLE001 -- the failure must reach start()
            if self._ready is not None and not self._ready.done():
                self._ready.set_exception(exc)

    async def _serve(self) -> None:
        """Hold the connection open in ONE task, for the reason given in the module docstring."""
        from mcp import Client, StdioServerParameters

        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        params = StdioServerParameters(command=sys.executable, args=[self.server_path])
        try:
            async with Client(params) as client:
                names = [t.name for t in (await client.list_tools()).tools]
                self._client = client
                self._ready.set_result(names)
                await self._stop.wait()  # stays open for the whole session
        except BaseException as exc:  # noqa: BLE001
            if not self._ready.done():
                self._ready.set_exception(exc)
            # Once ready, a failure here is teardown noise and the app is already shutting down.
        finally:
            self._client = None

    def close(self) -> None:
        """Shut the connection and the server subprocess down. Safe to call more than once."""
        loop, stop = self._loop, self._stop
        if loop is not None and stop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(stop.set)
            except RuntimeError:
                pass  # the loop is already gone
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._client, self.tools = None, []

    # ---- calling tools -----------------------------------------------------------------
    def call(self, tool: str, **arguments) -> dict:
        """Call a tool and return the dict it produced. Never raises; failures are returned.

        The shape matches the server's own: {"ok": True, "result": {...}} or
        {"ok": False, "error": "<tag>", "reason": "<readable>"}.
        """
        if not self.available:
            return {"ok": False, "error": "mcp_unavailable",
                    "reason": self.error or "the chemistry server was never started"}
        try:
            future = asyncio.run_coroutine_threadsafe(self._call(tool, arguments), self._loop)
            return future.result(timeout=self.timeout)
        except concurrent.futures.TimeoutError:
            return {"ok": False, "error": "mcp_timeout",
                    "reason": f"{tool} did not answer within {self.timeout:g}s"}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": "mcp_call_failed",
                    "reason": f"{type(exc).__name__}: {exc}"}

    async def _call(self, tool: str, arguments: dict) -> dict:
        result = await self._client.call_tool(tool, arguments)
        # NOTE: the pinned SDK (mcp 2.3.0) uses snake_case model fields -- `is_error`, not the
        # camelCase `isError` of the 1.x docs. A tool's return value arrives as JSON text in the
        # first content block; `structured_content` is None because the tools are annotated
        # `-> dict`, which gives the SDK no output schema to build from.
        text = result.content[0].text if result.content else ""
        if result.is_error:
            return {"ok": False, "error": "tool_error", "reason": text or "no detail given"}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"ok": False, "error": "bad_payload", "reason": text[:200]}


# ---- turning tool output into something a person wants to read -------------------------

def _fmt_drug_likeness(r: dict, label: str) -> list:
    lines = [f"Drug-likeness of {label}:",
             f"  QED {r['qed']:.2f}   (0 = not drug-like, 1 = ideal)"]
    if r["n_violations"] == 0:
        lines.append("  Passes all six Lipinski rule-of-5 and Veber bounds.")
        return lines
    verdict = r["verdict"]
    lines.append(f"  {verdict[:1].upper()}{verdict[1:]}:")
    for check in r["checks"]:
        if not check["within_limit"]:
            lines.append(f"    {check['property']}: {check['value']} "
                         f"(limit {check['limit']}, over by {check['exceeded_by']})")
    return lines


def _fmt_identity(r: dict, label: str) -> list:
    return [f"Identity of {label}:",
            f"  Formula          {r['formula']}",
            f"  Exact mass       {r['exact_mass']}",
            f"  InChIKey         {r['inchikey']}",
            f"  Canonical SMILES {r['canonical_smiles']}",
            f"  Heavy atoms      {r['heavy_atoms']}"]


def _fmt_scaffold(r: dict, label: str) -> list:
    if not r["has_ring_system"]:
        return [f"Scaffold of {label}: none -- this molecule has no ring system, so its "
                "Bemis-Murcko scaffold is empty."]
    total = r["scaffold_heavy_atoms"] + r["side_chain_heavy_atoms"]
    return [f"Scaffold of {label}: {r['murcko_scaffold']}",
            f"  {r['scaffold_heavy_atoms']} of {total} heavy atoms are the ring system; "
            f"{r['side_chain_heavy_atoms']} are side chains."]


def _fmt_similarity(r: dict, label: str) -> list:
    return [f"Similarity of {label}:",
            f"  Tanimoto {r['tanimoto']:.4f} -- {r['reading']}",
            f"  ({r['fingerprint']})"]


_FORMATTERS = {
    "drug_likeness": _fmt_drug_likeness,
    "identity": _fmt_identity,
    "scaffold": _fmt_scaffold,
    "similarity": _fmt_similarity,
}

#: Tool name -> (friendly label, the argument names it needs).
TOOLS = {
    "drug_likeness": ("Drug-likeness", ("smiles",)),
    "identity": ("Identity", ("smiles",)),
    "scaffold": ("Scaffold", ("smiles",)),
    "similarity": ("Similarity", ("smiles_a", "smiles_b")),
}


#: One-line forms for the conversation-memory history list, which prints one row per answer.
_SUMMARIES = {
    "drug_likeness": lambda r: f"QED {r['qed']:.2f}, {r['n_violations']} bound(s) broken",
    "identity": lambda r: f"{r['formula']}, InChIKey {r['inchikey']}",
    "scaffold": lambda r: r["murcko_scaffold"],
    "similarity": lambda r: f"Tanimoto {r['tanimoto']:.4f} ({r['reading']})",
}


def summary(tool: str, payload: dict) -> str:
    """A one-line form of a tool's reply, for the session history."""
    if not payload.get("ok"):
        return "failed"
    fn = _SUMMARIES.get(tool)
    return fn(payload["result"]) if fn else "done"


def describe(tool: str, payload: dict, label: str) -> str:
    """Render a tool's reply as text for the user, including when the call failed."""
    if not payload.get("ok"):
        reason = payload.get("reason", "no reason given")
        if payload.get("error") == "invalid_smiles":
            return f"I couldn't read that molecule: {reason}"
        if payload.get("error") in ("mcp_unavailable", "mcp_timeout", "mcp_call_failed"):
            return (f"My extra chemistry tools aren't reachable right now ({reason}). "
                    "The eight standard properties still work.")
        return f"{tool} failed: {reason}"
    formatter = _FORMATTERS.get(tool)
    if formatter is None:
        return f"{tool}: {json.dumps(payload['result'])}"
    return "\n".join(formatter(payload["result"], label))
