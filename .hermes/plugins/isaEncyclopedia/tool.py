from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent
DATA_DIR = PLUGIN_DIR / "data"

DEFAULT_PDFS = {
    "rdna3": str(DATA_DIR / "rdna3-shader-instruction-set-architecture-feb-2023_0.pdf"),
    "rdna4": str(DATA_DIR / "rdna4-instruction-set-architecture.pdf"),
}

TOKEN_RE = re.compile(
    r"\b(?:s|v|ds|flat|global|buffer|image|scratch|tbuffer|exp|lds|wmma|mfma)_[A-Za-z0-9_]+\b",
    re.IGNORECASE,
)


def isa_home() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def infer_arch(path: Path) -> str:
    lowered = path.name.lower()
    if "rdna3" in lowered:
        return "rdna3"
    if "rdna4" in lowered:
        return "rdna4"
    return "unknown"


def default_db_path(arch: str, output_dir: str | None = None) -> Path:
    root = Path(output_dir).expanduser() if output_dir else isa_home()
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{arch}_isa.sqlite"


def extract_pdf_pages(path: Path) -> list[tuple[int, str]]:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pypdf is required to build ISA databases. Install it in the Hermes Python "
            "environment or build with /home/DomainUsers/syliu/.vaoforce/isa_index_venv/bin/python."
        ) from exc
    reader = PdfReader(str(path))
    pages = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append((index, text))
    return pages


def context_for(lines: list[str], index: int, radius: int) -> str:
    start = max(0, index - radius)
    end = min(len(lines), index + radius + 1)
    return "\n".join(lines[start:end]).strip()


def init_db(db_path: Path, source_pdf: Path, arch: str) -> sqlite3.Connection:
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        CREATE TABLE entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            arch TEXT NOT NULL,
            source_pdf TEXT NOT NULL,
            page INTEGER NOT NULL,
            line INTEGER NOT NULL,
            token TEXT NOT NULL,
            normalized_token TEXT NOT NULL,
            snippet TEXT NOT NULL
        );
        CREATE INDEX idx_entries_token ON entries(normalized_token);
        CREATE INDEX idx_entries_arch ON entries(arch);
        CREATE INDEX idx_entries_page ON entries(page);
        """)
    conn.executemany(
        "INSERT INTO metadata(key, value) VALUES (?, ?)",
        [
            ("arch", arch),
            ("source_pdf", str(source_pdf)),
            ("created_at", str(time.time())),
            ("schema_version", "isa_encyclopedia_v1"),
        ],
    )
    return conn


def build_one_database(
    pdf_path: Path, output_dir: str | None, context_lines: int
) -> dict:
    if not pdf_path.exists():
        return {"success": False, "error": f"PDF not found: {pdf_path}"}
    arch = infer_arch(pdf_path)
    db_path = default_db_path(arch, output_dir)
    pages = extract_pdf_pages(pdf_path)
    conn = init_db(db_path, pdf_path, arch)
    rows = []
    for page_number, text in pages:
        lines = text.splitlines()
        for line_index, line in enumerate(lines, start=1):
            tokens = sorted(set(TOKEN_RE.findall(line)))
            if not tokens:
                continue
            snippet = context_for(lines, line_index - 1, context_lines)
            for token in tokens:
                token = token.lower()
                rows.append(
                    (
                        arch,
                        str(pdf_path),
                        page_number,
                        line_index,
                        token,
                        normalize_instruction(token),
                        snippet,
                    )
                )
    conn.executemany(
        """
        INSERT INTO entries(arch, source_pdf, page, line, token, normalized_token, snippet)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()
    return {
        "success": True,
        "arch": arch,
        "source_pdf": str(pdf_path),
        "db_path": str(db_path),
        "pages": len(pages),
        "entries": len(rows),
    }


def build_isa_database(params, **kwargs):
    del kwargs
    pdf_paths = params.get("pdf_paths") or list(DEFAULT_PDFS.values())
    output_dir = params.get("output_dir")
    force = bool(params.get("force_rebuild"))
    context_lines = int(params.get("context_lines") or 8)
    results = []
    for raw_path in pdf_paths:
        path = Path(raw_path).expanduser()
        arch = infer_arch(path)
        db_path = default_db_path(arch, output_dir)
        if db_path.exists() and not force:
            results.append(
                {
                    "success": True,
                    "cached": True,
                    "arch": arch,
                    "source_pdf": str(path),
                    "db_path": str(db_path),
                }
            )
            continue
        results.append(build_one_database(path, output_dir, context_lines))
    return json.dumps(
        {"success": all(item.get("success") for item in results), "results": results},
        ensure_ascii=False,
    )


def normalize_instruction(value: str) -> str:
    text = str(value or "").strip().lower()
    text = text.split()[0] if text else ""
    text = text.split("(")[0]
    text = text.strip(",;:")
    # ATT may include operands after the mnemonic; keep the mnemonic only.
    match = TOKEN_RE.search(text)
    return match.group(0).lower() if match else text


def category_notes(token: str) -> dict:
    token = normalize_instruction(token)
    notes = []
    category = "unknown"
    if token.startswith("s_waitcnt"):
        category = "wait counter / memory dependency"
        notes = [
            "vmcnt waits usually point to VMEM/global memory dependencies.",
            "lgkmcnt waits usually point to LDS/scalar memory dependencies.",
            "Check nearby instructions because waits often charge latency to dependency boundaries.",
        ]
    elif token.startswith("ds_"):
        category = "LDS / data share"
        notes = ["Check LDS access pattern, bank conflicts, and synchronization."]
    elif token.startswith(("global_", "buffer_", "flat_", "scratch_")):
        category = "global/vector memory"
        notes = [
            "Check coalescing, vector width, cache behavior, and outstanding memory latency."
        ]
    elif token.startswith("v_"):
        category = "VALU/vector instruction"
        notes = [
            "Check data dependencies, VGPR pressure, and whether independent work can hide latency."
        ]
    elif token.startswith("s_"):
        category = "scalar instruction"
        notes = [
            "Check SGPR dependencies, scalar memory, and control-flow setup overhead."
        ]
    elif "mfma" in token or "wmma" in token:
        category = "matrix instruction"
        notes = [
            "Check matrix pipe utilization, operand layout, and register pressure."
        ]
    return {"category": category, "optimization_notes": notes}


def candidate_db_paths(arch: str, db_path: str | None = None) -> list[Path]:
    if db_path:
        return [Path(db_path).expanduser()]
    if arch in {"rdna3", "rdna4"}:
        return [default_db_path(arch)]
    return [default_db_path("rdna4"), default_db_path("rdna3")]


def query_db(path: Path, token: str, limit: int) -> list[dict]:
    if not path.exists():
        return []
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    normalized = normalize_instruction(token)
    fallback_prefixes = []
    parts = normalized.split("_")
    if len(parts) >= 2:
        fallback_prefixes.append("_".join(parts[:2]))
    if len(parts) >= 3 and parts[0] in {"global", "buffer", "flat", "ds"}:
        fallback_prefixes.append("_".join(parts[:2]))
    rows = conn.execute(
        """
        SELECT arch, source_pdf, page, line, token, snippet
        FROM entries
        WHERE normalized_token = ?
        ORDER BY page, line
        LIMIT ?
        """,
        (normalized, limit),
    ).fetchall()
    if not rows:
        rows = conn.execute(
            """
            SELECT arch, source_pdf, page, line, token, snippet
            FROM entries
            WHERE normalized_token LIKE ? OR token LIKE ?
            ORDER BY page, line
            LIMIT ?
            """,
            (f"{normalized}%", f"{normalized}%", limit),
        ).fetchall()
    for fallback in fallback_prefixes:
        if rows:
            break
        rows = conn.execute(
            """
            SELECT arch, source_pdf, page, line, token, snippet
            FROM entries
            WHERE normalized_token LIKE ? OR token LIKE ?
            ORDER BY page, line
            LIMIT ?
            """,
            (f"{fallback}%", f"{fallback}%", limit),
        ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def lookup_amd_isa_instruction(params, **kwargs):
    del kwargs
    instruction = params.get("instruction") or ""
    arch = params.get("arch") or "auto"
    limit = int(params.get("limit") or 8)
    token = normalize_instruction(instruction)
    matches = []
    for db_path in candidate_db_paths(arch, params.get("db_path")):
        matches.extend(query_db(db_path, token, limit - len(matches)))
        if len(matches) >= limit:
            break
    notes = category_notes(token)
    return json.dumps(
        {
            "success": True,
            "instruction": instruction,
            "normalized_instruction": token,
            **notes,
            "matches": matches[:limit],
            "source_of_truth": "Use the PDF snippets and page references as source of truth; category notes are heuristic.",
            "next_action": "Open the referenced PDF page/section for final confirmation before making optimization decisions.",
        },
        ensure_ascii=False,
    )


def search_db(path: Path, query: str, limit: int) -> list[dict]:
    if not path.exists():
        return []
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    like = f"%{query}%"
    rows = conn.execute(
        """
        SELECT arch, source_pdf, page, line, token, snippet
        FROM entries
        WHERE token LIKE ? OR snippet LIKE ?
        ORDER BY page, line
        LIMIT ?
        """,
        (like, like, limit),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def search_amd_isa(params, **kwargs):
    del kwargs
    query = str(params.get("query") or "").strip()
    arch = params.get("arch") or "auto"
    limit = int(params.get("limit") or 12)
    matches = []
    for db_path in candidate_db_paths(arch, params.get("db_path")):
        matches.extend(search_db(db_path, query, limit - len(matches)))
        if len(matches) >= limit:
            break
    return json.dumps(
        {"success": True, "query": query, "matches": matches[:limit]},
        ensure_ascii=False,
    )
