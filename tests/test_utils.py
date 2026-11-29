"""Unit tests for shared utilities (slugs, filename sanitization, path safety)."""
from __future__ import annotations

from pathlib import Path

from bwa_utils import resolve_safe_path, safe_image_filename, safe_slug, strip_env_val


def test_strip_env_val():
    assert strip_env_val('  "abc123"  ') == "abc123"
    assert strip_env_val(" 'xyz' ") == "xyz"
    assert strip_env_val(None) == ""


def test_safe_slug_basic_and_max_len():
    assert safe_slug("Hello, World! (2026)") == "hello_world_2026"
    assert safe_slug("   !!!   ") == "blog"
    long_title = "word " * 40
    slug = safe_slug(long_title, max_len=40)
    assert len(slug) <= 40
    assert not slug.endswith("_")


def test_safe_image_filename_prevents_traversal_and_invalid_chars():
    assert safe_image_filename("../../etc/passwd") == "passwd"
    assert safe_image_filename(r"..\secret\my:diag*?.png") == "my_diag__.png"
    assert safe_image_filename("   ...  ") == "image.png"
    assert safe_image_filename("qkv_flow.png") == "qkv_flow.png"


def test_resolve_safe_path_stays_inside_base(tmp_path: Path):
    p = resolve_safe_path(tmp_path, "../../nested/diagram.png")
    assert p.parent == tmp_path.resolve()
    assert p.name == "diagram.png"
