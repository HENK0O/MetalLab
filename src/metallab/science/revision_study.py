"""Bounded lexical tracing of immutable source objects for reviewable inference experiments."""

from __future__ import annotations

import bisect
import hashlib
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from .evidence import SYMBOL, _supported
from .snapshots import SOURCE_SUFFIXES, ScienceError, _tree, git

MAX_FILES = 320
MAX_BYTES = 20 * 1024**2
MAX_FILE_BYTES = 2 * 1024**2
MAX_LINES = 300_000
MAX_MATCHES = 500
TEST = re.compile(
    r"(?:^|[/_.-])(?:tests?|bench(?:marks?|es)?|proofs?|kani|harness)(?:[/_.-]|$)", re.IGNORECASE
)
ARCHIVE = re.compile(
    r"(?:^|/)(?:docs|before|after|candidate-source|baseline-source|archive|artifacts|examples|scripts|tools|fixtures|windows)(?:/|$)",
    re.IGNORECASE,
)
CALL = re.compile(r"\b([A-Za-z_]\w{3,90})\s*(?:::<[^>\n]{1,80}>)?\s*\(")
SKIP_CALLS = {
    "self",
    "from",
    "into",
    "match",
    "Some",
    "None",
    "unwrap",
    "expect",
    "append",
    "enumerate",
    "range",
    "return",
    "clone",
    "collect",
    "len",
    "assert",
    "drop",
    "print",
    "format",
    "as_ref",
    "as_mut",
    "is_some",
    "is_none",
    "unwrap_or",
    "unwrap_or_else",
    "with_capacity",
    "push",
    "break",
    "continue",
    "while",
    "else",
    "super",
    "when",
}
# Each proposed measurement corresponds to an actual lexical operation in the selected definition.
OPERATIONS = (
    (
        "host wait or scalar read",
        r"\.(?:item|wait_until_completed|waitUntilCompleted|synchronize)\s*\(|\b(?:synchronize|waitUntilCompleted)\s*\(",
        "Trace host wait duration and the device dependency that releases each wait.",
    ),
    (
        "buffer allocation or copy",
        r"\b(?:to_vec|to_owned|clone|copy_from_slice|copy_nonoverlapping|memcpy|with_capacity|allocate|empty|zeros|concatenate|contiguous)\s*\(|\bvec!\s*\[",
        "Count allocations and copied bytes per shape and record buffer lifetimes across decode steps.",
    ),
    (
        "dispatch or evaluation",
        r"\b(?:async_eval|eval|dispatch\w*|enqueue\w*|qmv\w*|qmm\w*|scaled_dot_product_attention)\s*\(",
        "Capture device dispatch count, shapes and elapsed time for this site with the same model and workload.",
    ),
    (
        "state mutation",
        r"\b(?:truncate|resize|extend_from_slice|rollback\w*|update_and_fetch|commit_state|clear_cache)\s*\(",
        "Record the mutation frequency and sizes and compare continuation tokens across a rollback or growth boundary.",
    ),
    (
        "verification call",
        r"\b(?:verify\w*|speculative_generate\w*|accept_draft\w*)\s*\(",
        "Record verifier width, accepted prefix and wall time for zero, partial and full acceptance.",
    ),
)
OPS = [(name, re.compile(pattern, re.IGNORECASE), measurement) for name, pattern, measurement in OPERATIONS]


@dataclass
class Source:
    path: str
    blob: str
    lines: list[str]
    symbols: dict[int, str]
    starts: list[int]
    tests: list[tuple[int, int]]
    test_file: bool
    ends: dict[int, int]

    def owner(self, line):
        pos = bisect.bisect_right(self.starts, line) - 1
        return self.symbols[self.starts[pos]] if pos >= 0 and line <= self.ends[self.starts[pos]] else ""

    def is_test(self, line):
        return self.test_file or any(a <= line <= b for a, b in self.tests)


def _read_source(path, oid, raw):
    if b"\0" in raw:
        return None
    try:
        lines = [line[:640] for line in raw.decode("utf-8").splitlines()]
    except UnicodeError:
        return None
    symbols = {}
    tests = []
    start = None
    for n, line in enumerate(lines, 1):
        match = SYMBOL.match(line)
        if match:
            symbols[n] = match[1] or match[2]
        if path.endswith(".rs"):
            if start is None and line.strip() in {"#[cfg(test)]", "#[test]", "#[kani::proof]"}:
                start = n
            elif start is not None and line.startswith("}"):
                tests.append((start, n))
                start = None
    if start is not None:
        tests.append((start, len(lines)))
    starts = sorted(symbols)
    ends = {}
    for i, first in enumerate(starts):
        last = starts[i + 1] - 1 if i + 1 < len(starts) else len(lines)
        definition = lines[first - 1]
        indent = len(definition) - len(definition.lstrip())
        # Avoid assigning module-level statements to the preceding definition.
        # Multiline declarations fall back to the next symbol when their terminator
        # is unrecognized. Rust/C++ closing braces use the definition indentation.
        if path.endswith(".py"):
            for n in range(first + 1, last + 1):
                value = lines[n - 1]
                if (
                    value.strip()
                    and not value.lstrip().startswith(("#", ")", "]"))
                    and len(value) - len(value.lstrip()) <= indent
                ):
                    last = n - 1
                    break
        elif definition.rstrip().endswith((";", "}")):
            last = first
        else:
            for n in range(first + 1, last + 1):
                value = lines[n - 1]
                if value.lstrip().startswith("}") and len(value) - len(value.lstrip()) <= indent:
                    last = n
                    break
        ends[first] = last
    return Source(path, oid, lines, symbols, starts, tests, bool(TEST.search(path)), ends)


def _rank(path, scope):
    lower = path.lower()
    score = 2 * int(lower.startswith(("native/", "mlx_lm/", "src/")))
    score += 2 * int(
        any(k in lower for k in ("decode", "model", "generate", "kernel", "cache", "bridge", "mtp"))
    )
    family = scope.get("architecture", "").lower()
    for key in ("qwen", "gemma", "llama", "lfm", "inkling", "mistral", "deepseek", "ling"):
        if key in lower:
            score += 6 if key in family else -4
    if scope.get("adapter") == "mlxl3" and lower.startswith(("native/src/gpu/", "apps/")):
        score -= 12
    return -score, path


def read_revision(snapshot, scope):
    """Select source and tests independently from the general text index and verify every Git blob."""
    repo = snapshot["repository"]
    eligible = [
        (path, oid, size)
        for mode, oid, size, path in _tree(repo, snapshot["commit"])
        if mode in {"100644", "100755"}
        and 0 < size <= MAX_FILE_BYTES
        and PurePosixPath(path).suffix.lower() in SOURCE_SUFFIXES
        and _supported(path)
        and not ARCHIVE.search(path)
    ]
    ordered = sorted(eligible, key=lambda row: _rank(row[0], scope))
    chosen = []
    source_count = test_count = planned_bytes = 0
    for path, oid, size in ordered:
        test = bool(TEST.search(path))
        if (
            planned_bytes + size > MAX_BYTES
            or (test and test_count >= 80)
            or (not test and source_count >= 240)
        ):
            continue
        chosen.append((path, oid, size))
        planned_bytes += size
        test_count += int(test)
        source_count += int(not test)
        if len(chosen) >= MAX_FILES:
            break
    texts: dict[str, Source] = {}
    lines = scanned_bytes = 0
    for offset in range(0, len(chosen), 12):
        batch = chosen[offset : offset + 12]
        result = git(
            repo,
            "cat-file",
            "--batch",
            data="".join(oid + "\n" for _, oid, _ in batch).encode(),
            timeout=12,
        ).stdout
        at = 0
        for path, oid, size in batch:
            end = result.find(b"\n", at)
            if end < 0 or result[at:end] != f"{oid} blob {size}".encode():
                raise ScienceError("The revision study could not verify a selected Git object.")
            raw = result[end + 1 : end + 1 + size]
            at = end + size + 2
            algorithm = "sha1" if len(oid) == 40 else "sha256"
            if hashlib.new(algorithm, f"blob {size}\0".encode() + raw).hexdigest() != oid:
                raise ScienceError("The revision study found an inconsistent source object.")
            source = _read_source(path, oid, raw)
            if source is None or lines + len(source.lines) > MAX_LINES:
                continue
            texts[path] = source
            lines += len(source.lines)
            scanned_bytes += size
    return texts, {
        "eligible_files": len(eligible),
        "files_read": len(texts),
        "test_files_read": sum(x.test_file for x in texts.values()),
        "lines_read": lines,
        "bytes_read": scanned_bytes,
        "file_limit": MAX_FILES,
        "byte_limit": MAX_BYTES,
        "line_limit": MAX_LINES,
    }


def cross_reference(texts, target, make_anchor, score):
    """Resolve exact lexical calls and a definition body, preserving uncertainty in static dispatch."""
    result: dict = {
        "target_id": target["id"],
        "callers": [],
        "callees": [],
        "tests": [],
        "operations": [],
        "limits": {"references_per_role": 4, "definition_lines": 120, "symbol_matches": MAX_MATCHES},
        "interpretation": "Lexical calls and definitions are static leads. Overloads, dynamic dispatch and generated code require a runtime capture.",
    }
    symbol = target.get("symbol") or ""
    if not re.fullmatch(r"[A-Za-z_]\w{2,90}", symbol):
        return result
    target_source = texts.get(target["path"])
    calls: dict[str, int] = {}
    operations: dict[str, dict] = {}
    if target_source:
        n = target["line_start"]
        i = bisect.bisect_right(target_source.starts, n) - 1
        if i >= 0 and target_source.owner(n) == symbol:
            start = target_source.starts[i]
            first, last = max(start, n - 48), min(target_source.ends[start] + 1, n + 72)
            result["definition"] = make_anchor(target_source, start, "definition")
            result["inspected_lines"] = [first, last - 1]
            for line_no in range(first, last):
                line = target_source.lines[line_no - 1]
                if line_no == start or line.lstrip().startswith(("//", "#", "*", "/*")):
                    continue
                for name, expr, marker in OPS:
                    if expr.search(line) and (
                        name not in operations
                        or abs(line_no - n) < abs(operations[name]["anchor"]["line_start"] - n)
                    ):
                        operations[name] = {
                            "operation": name,
                            "anchor": make_anchor(target_source, line_no, "source operation"),
                            "measurement": marker,
                        }
                for callee in CALL.findall(line):
                    if callee != symbol and callee not in SKIP_CALLS and len(calls) < 100:
                        calls.setdefault(callee, line_no)
    result["operations"] = sorted(
        operations.values(), key=lambda op: abs(op["anchor"]["line_start"] - target["line_start"])
    )[:5]
    pattern = re.compile(r"(?<!\w)" + re.escape(symbol) + r"\s*(?:::<[^>\n]{1,80}>)?\s*\(")
    n_matches = 0
    found: dict[str, set] = {"callers": set(), "tests": set(), "callees": set()}
    for doc in texts.values():
        for line_no, name in doc.symbols.items():
            if (
                name in calls
                and target_source
                and len(result["callees"]) < 4
                and not doc.is_test(line_no)
                and score(doc.path, name, doc.lines[line_no - 1]) >= 0
            ) and name not in found["callees"]:
                found["callees"].add(name)
                result["callees"].append(
                    {
                        "call": make_anchor(target_source, calls[name], "outgoing call"),
                        "definition": make_anchor(doc, line_no, "possible callee"),
                    }
                )
        if n_matches >= MAX_MATCHES:
            continue
        for line_no, line in enumerate(doc.lines, 1):
            if (
                symbol not in line
                or not pattern.search(line)
                or doc.symbols.get(line_no) == symbol
                or line.lstrip().startswith(("//", "#", "*", "/*"))
            ):
                continue
            n_matches += 1
            owner = doc.owner(line_no)
            test = doc.is_test(line_no)
            role = "tests" if test else "callers"
            unique = (doc.path, owner)
            if (
                len(result[role]) < 4
                and unique not in found[role]
                and (test or score(doc.path, owner, line) >= 0)
            ):
                found[role].add(unique)
                result[role].append(
                    make_anchor(doc, line_no, "test reference" if test else "incoming call")
                )
            if n_matches >= MAX_MATCHES:
                break
    result["symbol_matches_reviewed"] = n_matches
    return result


def locate_implementations(texts, pattern, make_anchor, score):
    """Search live-source bodies, including files missing from the general text index."""
    candidates = []
    count = 0
    for doc in texts.values():
        if doc.test_file:
            continue
        best = None
        for n, line in enumerate(doc.lines, 1):
            if not pattern.search(line) or doc.is_test(n):
                continue
            weight = score(doc.path, doc.owner(n), line)
            if weight < 0:
                continue
            if best is None or weight > best[0]:
                best = (weight, n)
            count += 1
            if count >= 2400:
                break
        if best:
            candidates.append((-best[0], doc.path, best[1], doc))
        if count >= 2400:
            break
    candidates.sort(key=lambda x: x[:3])
    return [make_anchor(doc, n, "implementation") for _, _, n, doc in candidates[:4]], count
