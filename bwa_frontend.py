from __future__ import annotations

import json
import os
import re
import time
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple

import pandas as pd
import streamlit as st

# -----------------------------
# Import your compiled LangGraph app
# -----------------------------
from bwa_backend import (
    app,
    get_images_dir,
    get_output_dir,
    get_token_stats,
    load_blog_metadata,
    validate_config,
)
from bwa_utils import safe_slug


# -----------------------------
# Helpers
# -----------------------------
def extract_blog_image_paths(md_text: str, images_dir: Path) -> List[Path]:
    """Return existing local image Paths referenced in `md_text`, preserving order."""
    seen: set[Path] = set()
    paths: List[Path] = []
    for m in _MD_IMG_RE.finditer(md_text or ""):
        src = (m.group("src") or "").strip()
        if not src or src.startswith(("http://", "https://")):
            continue
        candidate = Path(src.lstrip("./"))
        if not candidate.exists():
            candidate = images_dir / Path(src).name
        if candidate.exists() and candidate.is_file():
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                paths.append(candidate)
    return paths


def bundle_zip(md_text: str, md_filename: str, images_dir: Path) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(md_filename, md_text.encode("utf-8"))
        for p in extract_blog_image_paths(md_text, images_dir):
            z.write(p, arcname=f"images/{p.name}")
    return buf.getvalue()


def images_zip(images_dir: Path, files: Optional[List[Path]] = None) -> Optional[bytes]:
    target_files = files if files is not None else (
        [p for p in images_dir.rglob("*") if p.is_file()] if images_dir.exists() and images_dir.is_dir() else []
    )
    if not target_files:
        return None
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in target_files:
            if p.is_file():
                z.write(p, arcname=f"images/{p.name}")
    return buf.getvalue()


# -----------------------------
# Graph streaming — single execution
# -----------------------------
def run_graph_once(graph_app, inputs: Dict[str, Any]):
    """
    Stream graph progress AND capture the final state in a single execution.

    Yields:
        ("update", node_name: str, partial_state: dict)   — after each node completes
        ("final",  None,          final_state: dict)       — once, at the very end

    The graph is executed EXACTLY once; runtime/provider errors inside stream()
    propagate immediately without falling back to a duplicate invoke().
    """
    accumulated: Dict[str, Any] = dict(inputs)
    stream_started = False

    try:
        for step in graph_app.stream(inputs, stream_mode="updates"):
            stream_started = True
            if isinstance(step, dict):
                for node_name, node_output in step.items():
                    if isinstance(node_output, dict):
                        for k, v in node_output.items():
                            if k == "sections" and node_name == "worker" and isinstance(v, list):
                                accumulated["sections"] = list(accumulated.get("sections") or []) + v
                            else:
                                accumulated[k] = v
                    yield ("update", node_name, dict(accumulated))
        yield ("final", None, accumulated)
        return
    except (NotImplementedError, AttributeError, TypeError) as stream_err:
        if stream_started:
            raise RuntimeError(f"Graph execution failed during stream: {stream_err}") from stream_err
    except Exception as exec_err:
        raise RuntimeError(f"Graph execution failed: {exec_err}") from exec_err

    # Fallback: single invoke() only when streaming is unsupported
    try:
        final = graph_app.invoke(inputs)
        yield ("final", None, final)
    except Exception as invoke_err:
        raise RuntimeError(f"Graph execution failed: {invoke_err}") from invoke_err


def extract_progress_summary(state: Dict[str, Any]) -> dict:
    """Build a compact progress dict for display."""
    plan = state.get("plan")
    plan_tasks = 0
    if isinstance(plan, dict):
        plan_tasks = len(plan.get("tasks", []))
    elif hasattr(plan, "tasks"):
        plan_tasks = len(plan.tasks)

    return {
        "mode": state.get("mode"),
        "needs_research": state.get("needs_research"),
        "queries": (state.get("queries") or [])[:5],
        "evidence_count": len(state.get("evidence") or []),
        "tasks": plan_tasks,
        "images": len(state.get("image_specs") or []),
        "sections_done": len(state.get("sections") or []),
    }


def format_node_label(node_name: str, summary: Dict[str, Any]) -> str:
    """Map internal LangGraph node names to concise progress messages."""
    if node_name == "router":
        return f"🔀 Routed topic → `{summary.get('mode') or 'unknown'}`"
    if node_name == "research":
        return f"🔎 Researched web sources ({summary.get('evidence_count', 0)} items)"
    if node_name == "orchestrator":
        return f"🧠 Planned outline ({summary.get('tasks', 0)} sections)"
    if node_name == "worker":
        return f"✍️ Writing sections ({summary.get('sections_done', 0)}/{summary.get('tasks', '?')})"
    if node_name == "reducer":
        return f"🖼️ Assembled blog & processed {summary.get('images', 0)} image(s)"
    return f"➡️ Node: `{node_name}`"


# -----------------------------
# Markdown renderer that supports local images
# -----------------------------
_MD_IMG_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)")
_CAPTION_LINE_RE = re.compile(r"^\*(?P<cap>.+)\*$")


def _resolve_image_path(src: str) -> Path:
    src = src.strip().lstrip("./")
    direct = Path(src).resolve()
    if direct.exists():
        return direct
    return (get_images_dir() / Path(src).name).resolve()


def render_markdown_with_local_images(md: str):
    matches = list(_MD_IMG_RE.finditer(md))
    if not matches:
        st.markdown(md, unsafe_allow_html=False)
        return

    parts: List[Tuple[str, str]] = []
    last = 0
    for m in matches:
        before = md[last : m.start()]
        if before:
            parts.append(("md", before))
        alt = (m.group("alt") or "").strip()
        src = (m.group("src") or "").strip()
        parts.append(("img", f"{alt}|||{src}"))
        last = m.end()

    tail = md[last:]
    if tail:
        parts.append(("md", tail))

    i = 0
    while i < len(parts):
        kind, payload = parts[i]

        if kind == "md":
            st.markdown(payload, unsafe_allow_html=False)
            i += 1
            continue

        alt, src = payload.split("|||", 1)

        caption = None
        if i + 1 < len(parts) and parts[i + 1][0] == "md":
            nxt = parts[i + 1][1].lstrip()
            if nxt.strip():
                first_line = nxt.splitlines()[0].strip()
                mcap = _CAPTION_LINE_RE.match(first_line)
                if mcap:
                    caption = mcap.group("cap").strip()
                    rest = "\n".join(nxt.splitlines()[1:])
                    parts[i + 1] = ("md", rest)

        if src.startswith("http://") or src.startswith("https://"):
            st.image(src, caption=caption or (alt or None), use_container_width=True)
        else:
            img_path = _resolve_image_path(src)
            if img_path.exists():
                st.image(str(img_path), caption=caption or (alt or None), use_container_width=True)
            else:
                st.warning(f"Image not found: `{src}` (looked for `{img_path}`)")

        i += 1


# -----------------------------
# Past blogs helpers
# -----------------------------
def list_past_blogs() -> List[Path]:
    cwd = get_output_dir()
    files = [p for p in cwd.glob("*.md") if p.is_file() and p.name.upper() != "README.MD"]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def read_md_file(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def extract_title_from_md(md: str, fallback: str) -> str:
    for line in md.splitlines():
        if line.startswith("# "):
            t = line[2:].strip()
            return t or fallback
    return fallback


def compute_markdown_stats(md_text: str) -> Dict[str, int]:
    """Compute word count, H2 section count, and estimated reading time in minutes."""
    text = md_text or ""
    words = len(re.findall(r"\b\w+\b", text))
    sections = sum(1 for line in text.splitlines() if line.lstrip().startswith("## "))
    reading_minutes = max(1, (words + 199) // 200) if words else 0
    return {"words": words, "sections": sections, "reading_minutes": reading_minutes}


def format_token_stats_rows(stats: Dict[str, Dict[str, int]]) -> List[Dict[str, Any]]:
    """Convert backend per-node token stats into table rows for Logs tab."""
    rows: List[Dict[str, Any]] = []
    for node_name, vals in (stats or {}).items():
        rows.append(
            {
                "node": node_name,
                "input_chars": vals.get("input_chars", 0),
                "est_input_tokens": vals.get("est_input_tokens", 0),
                "actual_input_tokens": vals.get("actual_input_tokens"),
                "actual_output_tokens": vals.get("actual_output_tokens"),
                "actual_total_tokens": vals.get("actual_total_tokens"),
            }
        )
    return rows


def build_loaded_blog_state(md_path: Path) -> Dict[str, Any]:
    """Load markdown and optional .meta.json sidecar into a session output dict."""
    md_text = read_md_file(md_path)
    meta = load_blog_metadata(md_path) or {}
    return {
        "plan": meta.get("plan"),
        "evidence": meta.get("evidence") or [],
        "image_specs": meta.get("image_specs") or [],
        "final": md_text,
        "loaded_from": md_path.name,
    }


def _has_streamlit_context() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


# -----------------------------
# Streamlit UI
# -----------------------------
def render_app() -> None:
    st.set_page_config(page_title="LangGraph Blog Writer", layout="wide")
    st.title("Blog Writing Agent")

    with st.sidebar:
        st.header("Generate New Blog")
        topic = st.text_area("Topic", height=120)
        as_of = st.date_input("As-of date", value=date.today())
        enable_images = st.checkbox("Generate AI Images (Cloudflare FLUX)", value=True)
        run_btn = st.button("🚀 Generate Blog", type="primary")

        with st.expander("Provider status", expanded=False):
            cfg = validate_config()
            st.write(f"- **Groq LLM:** {'✅ Configured' if cfg['groq_configured'] else '❌ Missing'} (`{cfg['groq_model']}`)")
            st.write(f"- **Tavily Search:** {'✅ Configured' if cfg['tavily_configured'] else '⚠️ Optional / Missing'}")
            st.write(f"- **Cloudflare FLUX:** {'✅ Configured' if cfg['cloudflare_configured'] else '⚠️ Optional / Missing'}")

        st.divider()
        st.subheader("Past blogs")

        past_files = list_past_blogs()
        if not past_files:
            st.caption("No saved blogs found (*.md in output folder).")
            selected_md_file = None
        else:
            blog_filter = st.text_input("Filter past blogs", value="", placeholder="Search title or filename...").strip().lower()
            options: List[str] = []
            file_by_label: Dict[str, Path] = {}
            for p in past_files[:50]:
                try:
                    md_text = read_md_file(p)
                    title = extract_title_from_md(md_text, p.stem)
                except Exception:
                    title = p.stem
                label = f"{title}  ·  {p.name}"
                if blog_filter and blog_filter not in label.lower():
                    continue
                options.append(label)
                file_by_label[label] = p

            if not options:
                st.caption("No matching blogs found.")
                selected_md_file = None
            else:
                selected_label = st.radio(
                    "Select a blog to load",
                    options=options,
                    index=0,
                    label_visibility="collapsed",
                )
                selected_md_file = file_by_label.get(selected_label)

                if st.button("📂 Load selected blog"):
                    if selected_md_file:
                        try:
                            loaded = build_loaded_blog_state(selected_md_file)
                            st.session_state["last_out"] = loaded
                            st.session_state["topic_prefill"] = extract_title_from_md(
                                loaded["final"], selected_md_file.stem
                            )
                            st.caption(f"Loaded `{selected_md_file.name}`")
                        except Exception as load_err:
                            st.error(f"Could not load `{selected_md_file.name}`: {load_err}")

    if "last_out" not in st.session_state:
        st.session_state["last_out"] = None

    if "logs" not in st.session_state:
        st.session_state["logs"] = []

    tab_plan, tab_evidence, tab_preview, tab_images, tab_logs = st.tabs(
        ["🧩 Plan", "🔎 Evidence", "📝 Markdown Preview", "🖼️ Images", "🧾 Logs"]
    )

    if run_btn:
        if not topic.strip():
            st.warning("Please enter a topic.")
            st.stop()

        st.session_state["logs"] = []

        inputs: Dict[str, Any] = {
            "topic": topic.strip(),
            "mode": "",
            "needs_research": False,
            "queries": [],
            "evidence": [],
            "plan": None,
            "as_of": as_of.isoformat(),
            "recency_days": 7,
            "sections": [],
            "merged_md": "",
            "md_with_placeholders": "",
            "image_specs": [],
            "generate_images": enable_images,
            "final": "",
        }

        status = st.status("Running graph…", expanded=True)
        progress_area = st.empty()
        started_at = time.perf_counter()

        try:
            for kind, node_name, state_snapshot in run_graph_once(app, inputs):
                if kind == "update":
                    summary = extract_progress_summary(state_snapshot)
                    status.write(format_node_label(str(node_name), summary))
                    progress_area.json(summary)
                    log_entry = f"[update:{node_name}] {json.dumps(summary, default=str)}"
                    st.session_state["logs"].append(log_entry)

                elif kind == "final":
                    elapsed = time.perf_counter() - started_at
                    st.session_state["last_out"] = state_snapshot
                    status.update(label=f"✅ Done ({elapsed:.1f}s)", state="complete", expanded=False)
                    st.session_state["logs"].append(f"[final] Graph completed in {elapsed:.1f}s.")

        except Exception as exc:
            status.update(label="❌ Error", state="error", expanded=True)
            st.error(f"Graph execution failed: {exc}")
            st.session_state["logs"].append(f"[ERROR] {exc}")

    out = st.session_state.get("last_out")
    if out:
        with tab_plan:
            st.subheader("Plan")
            plan_obj = out.get("plan")
            if not plan_obj:
                st.info("No plan found in output.")
            else:
                if hasattr(plan_obj, "model_dump"):
                    plan_dict = plan_obj.model_dump()
                elif isinstance(plan_obj, dict):
                    plan_dict = plan_obj
                else:
                    plan_dict = json.loads(json.dumps(plan_obj, default=str))

                st.write("**Title:**", plan_dict.get("blog_title"))
                cols = st.columns(3)
                cols[0].write("**Audience:** " + str(plan_dict.get("audience")))
                cols[1].write("**Tone:** " + str(plan_dict.get("tone")))
                cols[2].write("**Blog kind:** " + str(plan_dict.get("blog_kind", "")))

                tasks = plan_dict.get("tasks", [])
                if tasks:
                    df = pd.DataFrame(
                        [
                            {
                                "id": t.get("id"),
                                "title": t.get("title"),
                                "target_words": t.get("target_words"),
                                "requires_research": t.get("requires_research"),
                                "requires_citations": t.get("requires_citations"),
                                "requires_code": t.get("requires_code"),
                                "tags": ", ".join(t.get("tags") or []),
                            }
                            for t in tasks
                        ]
                    ).sort_values("id")
                    st.dataframe(df, use_container_width=True, hide_index=True)

                    with st.expander("Task details"):
                        st.json(tasks)

        with tab_evidence:
            st.subheader("Evidence")
            evidence = out.get("evidence") or []
            if not evidence:
                st.info("No evidence returned (maybe closed_book mode or no Tavily key/results).")
            else:
                rows = []
                for e in evidence:
                    if hasattr(e, "model_dump"):
                        e = e.model_dump()
                    rows.append(
                        {
                            "title": e.get("title"),
                            "published_at": e.get("published_at"),
                            "source": e.get("source"),
                            "url": e.get("url"),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        with tab_preview:
            st.subheader("Markdown Preview")
            final_md = out.get("final") or ""
            if not final_md:
                st.warning("No final markdown found.")
            else:
                stats = compute_markdown_stats(final_md)
                m1, m2, m3 = st.columns(3)
                m1.metric("Words", stats["words"])
                m2.metric("Sections", stats["sections"])
                m3.metric("Est. Read Time", f"{stats['reading_minutes']} min")

                render_markdown_with_local_images(final_md)

                with st.expander("📋 Raw Markdown", expanded=False):
                    st.code(final_md, language="markdown")

                plan_obj = out.get("plan")
                if hasattr(plan_obj, "blog_title"):
                    blog_title = plan_obj.blog_title
                elif isinstance(plan_obj, dict):
                    blog_title = plan_obj.get("blog_title", "blog")
                else:
                    blog_title = extract_title_from_md(final_md, "blog")

                md_filename = f"{safe_slug(blog_title)}.md"
                st.download_button(
                    "⬇️ Download Markdown",
                    data=final_md.encode("utf-8"),
                    file_name=md_filename,
                    mime="text/markdown",
                )

                bundle = bundle_zip(final_md, md_filename, get_images_dir())
                st.download_button(
                    "📦 Download Bundle (MD + images)",
                    data=bundle,
                    file_name=f"{safe_slug(blog_title)}_bundle.zip",
                    mime="application/zip",
                )

        with tab_images:
            st.subheader("Images")
            specs = out.get("image_specs") or []
            images_dir = get_images_dir()
            blog_md = out.get("final") or ""
            referenced_files = extract_blog_image_paths(blog_md, images_dir)

            if not specs and not referenced_files:
                st.info("No images generated or referenced for this blog.")
            else:
                if specs:
                    st.write("**Image plan:**")
                    display_specs = [
                        s.model_dump() if hasattr(s, "model_dump") else s for s in specs
                    ]
                    st.json(display_specs)

                if referenced_files:
                    for p in referenced_files:
                        st.image(str(p), caption=p.name, use_container_width=True)

                    z = images_zip(images_dir, files=referenced_files)
                    if z:
                        st.download_button(
                            "⬇️ Download Images (zip)",
                            data=z,
                            file_name="images.zip",
                            mime="application/zip",
                        )
                elif specs:
                    st.warning("Image specs exist, but no local image files were found.")

        with tab_logs:
            st.subheader("Logs")
            token_rows = format_token_stats_rows(get_token_stats())
            if token_rows:
                st.write("**Per-node token usage (latest run):**")
                st.dataframe(pd.DataFrame(token_rows), use_container_width=True, hide_index=True)

            all_logs = st.session_state.get("logs", [])
            log_text = "\n\n".join(all_logs[-80:])
            c1, c2 = st.columns([1, 4])
            if c1.button("🗑️ Clear logs"):
                st.session_state["logs"] = []
                st.rerun()
            if log_text:
                c2.download_button(
                    "⬇️ Download Logs",
                    data=log_text.encode("utf-8"),
                    file_name="bwa_run_logs.txt",
                    mime="text/plain",
                )

            st.text_area(
                "Event log",
                value=log_text,
                height=520,
            )

    else:
        st.info("Enter a topic and click **Generate Blog**.")


if __name__ == "__main__" or _has_streamlit_context():
    render_app()
