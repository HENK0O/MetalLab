"""Private supplemental profiles. Imported time spans never enter benchmark scoring."""

import contextlib
import hashlib
import os
import re
import stat
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from .runner import AdapterError

MAX_FILE = 32 * 1024**2
MAX_BUNDLE = 256 * 1024**2


def read_regular(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise AdapterError(
                "trace_size", "Choose a nonempty regular trace within the import size limit."
            )
        data = stream.read(limit + 1)
        if len(data) != info.st_size:
            raise AdapterError(
                "trace_changed", "The trace changed during import. Finish the capture first."
            )
    return data


def _trace_archive(path: Path, out) -> None:
    total = count = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as archive:
        for folder, dirs, files in os.walk(path):
            dirs.sort()
            for name in [*dirs, *files]:
                if (Path(folder) / name).is_symlink():
                    raise AdapterError(
                        "trace_path", "Materialize an Instruments trace without symbolic links."
                    )
            for name in sorted(files):
                p = Path(folder) / name
                count += 1
                if count > 4096:
                    raise AdapterError("trace_size", "Export one recording with fewer than 4096 files.")
                if not p.is_file() or p.stat().st_size > min(MAX_FILE, MAX_BUNDLE - total):
                    raise AdapterError("trace_size", "Export a smaller Instruments recording.")
                data = read_regular(p, min(MAX_FILE, MAX_BUNDLE - total)) if p.stat().st_size else b""
                total += len(data)
                archive.writestr(zipfile.ZipInfo(p.relative_to(path).as_posix()), data)
    if not count:
        raise AdapterError("trace_empty", "The trace bundle contains no recording files.")


def _xml_spans(data: bytes) -> list[dict]:
    if b"\x00" in data or re.search(rb"<!\s*(?:DOCTYPE|ENTITY)", data, re.IGNORECASE):
        raise AdapterError("trace_schema", "Export plain UTF-8 Instruments XML without a DTD.")
    try:
        # Decode explicitly before parsing to prevent alternate encodings bypassing DTD screening.
        root = ElementTree.fromstring(data.decode("utf-8"))
    except (UnicodeDecodeError, ElementTree.ParseError) as exc:
        raise AdapterError("trace_schema", "Select a well-formed UTF-8 xctrace export.") from exc
    if root.tag not in {"trace-query-result", "trace-toc"}:
        raise AdapterError("trace_schema", "Select an XML document exported by xctrace.")
    spans = []
    for i, row in enumerate(root.iter("row")):
        if i >= 1000:
            break
        start = row.find("start-time")
        duration = row.find("duration")
        entry = {"row": i + 1, "reference": f"row[{i + 1}]"}
        for node, key in ((start, "start_ns"), (duration, "duration_ns")):
            if node is not None and (node.text or "").strip().isdigit():
                entry[key] = int((node.text or "").strip())
        spans.append(entry)
    return spans


def import_profile(path, destination, run_id: str, phase: str = "unknown") -> dict:
    path = Path(path).expanduser().absolute()
    destination = Path(destination)
    if not run_id or phase not in {"load", "prefill", "decode", "generation", "process", "unknown"}:
        raise AdapterError("trace_scope", "Select a run and a documented trace phase.")
    if path.is_symlink() or destination.is_symlink():
        raise AdapterError(
            "trace_path", "Choose a regular local trace and an application-owned destination."
        )
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    if destination.resolve() == path.resolve() or path.resolve() in destination.resolve().parents:
        raise AdapterError("trace_path", "Keep imported recordings outside the source trace directory.")
    spans = []
    with tempfile.NamedTemporaryFile(mode="w+b", dir=destination, delete=False) as out:
        temp = Path(out.name)
        try:
            if path.suffix == ".trace" and path.is_dir():
                fmt = "instruments-bundle"
                _trace_archive(path, out)
            elif path.suffix in {".xml", ".sample", ".txt"}:
                raw = read_regular(path, MAX_FILE)
                if path.suffix == ".xml":
                    spans = _xml_spans(raw)
                    fmt = "xctrace-xml"
                else:
                    if (
                        b"Call graph:" not in raw
                        or b"Sampling process" not in raw[:2048]
                        and b"Analysis of sampling" not in raw[:2048]
                    ):
                        raise AdapterError(
                            "trace_schema", "Select a macOS sample report containing a call graph."
                        )
                    fmt = "macos-sample"
                    spans = [{"reference": "Call graph:", "byte_offset": raw.index(b"Call graph:")}]
                out.write(raw)
            else:
                raise AdapterError(
                    "trace_schema",
                    "Import an Instruments .trace, xctrace .xml, or macOS sample text report.",
                )
            out.flush()
            os.fsync(out.fileno())
            out.seek(0)
            sha = hashlib.file_digest(out, "sha256").hexdigest()
            final = destination / sha
            # Atomic rename replaces only the same content-addressed name under the private root.
            os.replace(temp, final)
            fd = os.open(destination, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            with contextlib.suppress(FileNotFoundError):
                temp.unlink()
    return {
        "schema_version": 1,
        "run_id": run_id,
        "phase": phase,
        "method": fmt,
        "sha256": sha,
        "size": final.stat().st_size,
        "spans": spans,
        "score_eligible": False,
        "visibility": "private",
        "timing_scope": "Supplementary capture. A user-selected phase label does not establish clock alignment.",
        "coverage": "Up to 1000 exported rows; timestamps with XML references alone remain unresolved."
        if fmt == "xctrace-xml"
        else "Original recording preserved; inspect native symbols in Instruments or the sample report.",
    }


def capture_cpu(
    engine, model, workload, *, destination, run_id, cancelled=None, timeout=120, runtime_profile=None
) -> dict:
    from . import benchmark

    if engine.get("kind") == "fixture" or not Path("/usr/bin/sample").is_file():
        raise AdapterError(
            "profile_unavailable", "A native macOS engine and the macOS sample tool are required."
        )
    with tempfile.TemporaryDirectory(prefix="metallab-profile-") as scratch:
        output = Path(scratch) / "cpu.sample"
        benchmark(
            engine,
            model,
            workload,
            timeout=timeout,
            cancelled=cancelled,
            workdir=scratch,
            _cpu_sample=output,
            **({"runtime_profile": runtime_profile} if runtime_profile else {}),
        )
        if not output.is_file() or not output.stat().st_size:
            raise AdapterError(
                "profile_unavailable",
                "macOS did not grant sampling access or the runtime exited before capture.",
            )
        result = import_profile(output, destination, run_id, "process")
        result["requested_duration_ms"] = 2000
        result["interval_ms"] = 10
        return result
