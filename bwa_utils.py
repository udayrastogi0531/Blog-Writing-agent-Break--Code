"""Shared pure helpers for slugification, path safety, and environment parsing."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

_WIN_INVALID_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def strip_env_val(val: Optional[str]) -> str:
    """Trim whitespace and matching single/double quotes from an env variable."""
    return (val or "").strip().strip('"').strip("'")


def safe_slug(title: str, max_len: int = 80) -> str:
    """
    Convert a blog title into a Windows-safe, URL-friendly filename stem.
    Truncates cleanly to `max_len` characters to avoid Windows MAX_PATH issues.
    """
    s = (title or "").strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_-")
    if len(s) > max_len:
        s = s[:max_len].rstrip("_-")
    return s or "blog"


def safe_image_filename(raw: str, default: str = "image.png") -> str:
    """
    Sanitize an LLM-supplied image filename against path traversal and
    OS-invalid characters (especially Windows reserved filename characters).
    """
    name = Path((raw or "").replace("\\", "/")).name
    name = _WIN_INVALID_RE.sub("_", name)
    name = name.strip(". ")
    if not name or name in {".", ".."}:
        return default
    return name


def resolve_safe_path(base_dir: Path, filename: str) -> Path:
    """
    Resolve `filename` inside `base_dir` and guarantee the resulting path
    cannot escape `base_dir` via directory traversal.
    """
    base_resolved = base_dir.resolve()
    target_resolved = (base_resolved / Path(filename).name).resolve()
    if target_resolved != base_resolved and base_resolved not in target_resolved.parents:
        raise ValueError(f"Unsafe output path outside {base_resolved}: {filename!r}")
    return target_resolved
