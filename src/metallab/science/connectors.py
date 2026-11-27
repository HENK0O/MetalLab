"""Bounded research inputs. Neither connector exposes execution tools."""

from __future__ import annotations

import http.client
import ipaddress
import json
import re
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import urlsplit

from .planner import PREFILL_STEPS, fingerprint
from .snapshots import ScienceError

MAX_FETCH = 96 * 1024
MAX_PROVIDER = 16 * 1024


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = False

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden = True

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = False

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _read(conn, method, path, body, cap):
    try:
        conn.request(
            method,
            path,
            body=body,
            headers={
                "Accept": "application/json,text/plain,text/html",
                "Content-Type": "application/json",
                "User-Agent": "MetalLab/1",
            },
        )
        response = conn.getresponse()
        declared = response.getheader("Content-Length")
        if response.status != 200 or (declared and int(declared) > cap):
            raise ScienceError(
                "The endpoint rejected this request, redirected it, or exceeded the response limit."
            )
        content = response.read(cap + 1)
        if len(content) > cap:
            raise ScienceError("The response exceeded its authorized size.")
        return content.decode("utf-8", "strict")
    finally:
        conn.close()


def public_note(url, *, enabled=False):
    """Fetch exactly one approved URL. The caller must reserve one call first."""
    if not enabled:
        raise ScienceError(
            "Enable and budget public retrieval for this session before requesting a source."
        )
    src = urlsplit(url)
    if src.scheme != "https" or src.query or src.fragment or src.username or src.password or src.port:
        raise ScienceError("Enter an approved HTTPS paper or immutable official source URL.")
    allowed = (
        src.netloc == "arxiv.org" and re.fullmatch(r"/abs/[0-9]{4}\.[0-9]{4,5}v[1-9][0-9]?", src.path)
    ) or (
        src.netloc == "raw.githubusercontent.com"
        and re.fullmatch(
            r"/(?:ml-explore/mlx(?:-lm)?|HENK0O/mlxl3)/[a-f0-9]{40}/(?:README\.md|opti\.md)", src.path
        )
    )
    if not allowed:
        raise ScienceError(
            "Choose a versioned arXiv abstract or a pinned README from an approved upstream."
        )
    body = _read(http.client.HTTPSConnection(src.netloc, timeout=4), "GET", src.path, None, MAX_FETCH)
    if src.netloc == "arxiv.org":
        parser = _Text()
        parser.feed(body)
        body = " ".join(parser.parts)
    return {
        "kind": "external claim",
        "url": url,
        "publisher": src.netloc,
        "version": src.path,
        "retrieved_at": datetime.now(UTC).isoformat(),
        "text": body[:24_000],
        "digest": fingerprint(body),
        "license": "Consult the source terms.",
        "applicability": "Review precision, model, shape and hardware before proposing a local trial.",
    }


def local_suggestion(endpoint, model, *, adapter, metric, allowed, evidence_ids, enabled=False):
    """Accept one recipe backed by supplied references, never arbitrary flags."""
    if not enabled:
        raise ScienceError(
            "Enable and budget the local provider for this session before requesting a proposal."
        )
    src = urlsplit(endpoint)
    try:
        ip = ipaddress.ip_address(src.hostname or "")
    except ValueError as exc:
        raise ScienceError("Use a literal loopback IP address for the local model provider.") from exc
    if (
        src.scheme != "http"
        or not ip.is_loopback
        or not src.port
        or src.username
        or src.password
        or src.query
        or src.fragment
        or src.path not in {"", "/", "/v1", "/v1/"}
    ):
        raise ScienceError("Use a loopback HTTP provider URL with a port and optional /v1 path.")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}", model):
        raise ScienceError(
            "Use a local model alias containing letters, numbers, dots, dashes or underscores."
        )
    if adapter not in {"mlxl3", "mlx-lm", "fixture"} or metric not in {"prefill_tps", "decode_tps"}:
        raise ScienceError("The provider may receive only a supported adapter and metric.")
    supported = [v for v in PREFILL_STEPS if v in allowed]
    refs = [v for v in evidence_ids[:12] if isinstance(v, str) and re.fullmatch("[0-9a-f]{16,64}", v)]
    if not refs or not supported:
        raise ScienceError("Select at least one evidence reference and one approved recipe.")
    inputs = {
        "adapter": adapter,
        "objective": metric,
        "allowed_prefill_step_size": supported,
        "evidence_ids": refs,
    }
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 128,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": "Return only a JSON object with integer prefill_step_size and string evidence_id chosen from the options.",
            },
            {"role": "user", "content": json.dumps(inputs)},
        ],
    }
    raw = _read(
        http.client.HTTPConnection(str(ip), src.port, timeout=5),
        "POST",
        "/v1/chat/completions",
        json.dumps(payload).encode(),
        MAX_PROVIDER,
    )
    try:
        proposal = json.loads(json.loads(raw)["choices"][0]["message"]["content"])
        if (
            set(proposal) != {"prefill_step_size", "evidence_id"}
            or type(proposal["prefill_step_size"]) is not int
            or proposal["prefill_step_size"] not in supported
            or proposal["evidence_id"] not in refs
        ):
            raise ValueError
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ScienceError(
            "The model did not return an authorized recipe with a verifiable reference."
        ) from exc
    return {
        "delta": {"prefill_step_size": proposal["prefill_step_size"]},
        "evidence_ids": [proposal["evidence_id"]],
        "provenance": "local provider suggestion",
        "review": "Check against prior attempts and session policy.",
    }
