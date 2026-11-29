from __future__ import annotations

import json
import os
import re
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
from bwa_backend import app, get_images_dir, get_output_dir
from bwa_utils import safe_slug


# -----------------------------
# Helpers
# -----------------------------


def bundle_zip(md_text: str, md_filename: str, images_dir: Path) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(md_filename, md_text.encode("utf-8"))
        if images_dir.exists() and images_dir.is_dir():
            for p in images_dir.rglob("*"):
                if p.is_file():
                    z.write(p, arcname=str(p))
    return buf.getvalue()


def images_zip(images_dir: Path) -> Optional[bytes]:
    if not images_dir.exists() or not images_dir.is_dir():
        return None
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in images_dir.rglob("*"):
            if p.is_file():
                z.write(p, arcname=str(p))
    return buf.getvalue()


# -----------------------------
# Graph streaming — FIXED to avoid double execution
# -----------------------------
def run_graph_once(graph_app, inputs: Dict[str, Any]):
    """
    Stream the graph progress AND capture the final state in a single execution.

    Yields:
        ("update", node_name: str, partial_state: dict)   — after each node completes
        ("final",  None,          final_state: dict)       — once, at the very end

    The graph is executed EXACTLY once; `invoke()` is never called separately.
    Strategy: stream with stream_mode="updates" and accumulate state incrementally.
    The last value snapshot is returned as the final state via a second stream pass
    using stream_mode="values" only if "updates" mode doesn't expose the full state.
    We use a single stream_mode="values" pass which yields the full state after
    every node — the last yielded value IS the final state.
    """
    final_state: Dict[str, Any] = {}
    last_node: Optional[str] = None

    # --- Primary strategy: stream_mode="values" ---
    # Each step yields the FULL accumulated state; the last step IS the final answer.
    # We also track node names by looking at updates in a parallel "updates" stream.
    # To avoid two executions, we use a single "updates" stream and manually
    # accumulate state from the partial dicts it emits.

    accumulated: Dict[str, Any] = dict(inputs)  # start from inputs
    stream_started = False

    try:
        for step in graph_app.stream(inputs, stream_mode="updates"):
            stream_started = True
            # step is {node_name: {key: value, ...}}
            if isinstance(step, dict):
                for node_name, node_output in step.items():
                    last_node = node_name
                    if isinstance(node_output, dict):
                        for k, v in node_output.items():
                            if k == "sections" and node_name == "worker" and isinstance(v, list):
                                accumulated["sections"] = list(accumulated.get("sections") or []) + v
                            else:
                                accumulated[k] = v
                    yield ("update", node_name, dict(accumulated))
        # Stream finished — accumulated IS the final state
        yield ("final", None, accumulated)
        return
    except (NotImplementedError, AttributeError, TypeError) as stream_err:
        if stream_started:
            raise RuntimeError(f"Graph execution failed during stream: {stream_err}") from stream_err
    except Exception as exec_err:
        raise RuntimeError(f"Graph execution failed: {exec_err}") from exec_err

    # --- Fallback: single invoke() only when streaming is unsupported ---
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


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="LangGraph Blog Writer", layout="wide")
st.title("Blog Writing Agent")

with st.sidebar:
    st.header("Generate New Blog")
    topic = st.text_area("Topic", height=120)
    as_of = st.date_input("As-of date", value=date.today())
    run_btn = st.button("🚀 Generate Blog", type="primary")

    st.divider()
    st.subheader("Past blogs")

    past_files = list_past_blogs()
    if not past_files:
        st.caption("No saved blogs found (*.md in current folder).")
        selected_md_file = None
    else:
        options: List[str] = []
        file_by_label: Dict[str, Path] = {}
        for p in past_files[:50]:
            try:
                md_text = read_md_file(p)
                title = extract_title_from_md(md_text, p.stem)
            except Exception:
                title = p.stem
            label = f"{title}  ·  {p.name}"
            options.append(label)
            file_by_label[label] = p

        selected_label = st.radio(
            "Select a blog to load",
            options=options,
            index=0,
            label_visibility="collapsed",
        )
        selected_md_file = file_by_label.get(selected_label)

        if st.button("📂 Load selected blog"):
            if selected_md_file:
                md_text = read_md_file(selected_md_file)
                st.session_state["last_out"] = {
                    "plan": None,
                    "evidence": [],
                    "image_specs": [],
                    "final": md_text,
                }
                st.session_state["topic_prefill"] = extract_title_from_md(
                    md_text, selected_md_file.stem
                )

# Topic prefill hint (non-mutating)
if "topic_prefill" in st.session_state and isinstance(
    st.session_state["topic_prefill"], str
):
    pass

# Storage for latest run
if "last_out" not in st.session_state:
    st.session_state["last_out"] = None

# Storage for logs across reruns
if "logs" not in st.session_state:
    st.session_state["logs"] = []

# Tabs
tab_plan, tab_evidence, tab_preview, tab_images, tab_logs = st.tabs(
    ["🧩 Plan", "🔎 Evidence", "📝 Markdown Preview", "🖼️ Images", "🧾 Logs"]
)

# -----------------------------
# Run the graph — single execution, no double invoke()
# -----------------------------
if run_btn:
    if not topic.strip():
        st.warning("Please enter a topic.")
        st.stop()

    # Clear logs for this run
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
        "final": "",
    }

    status = st.status("Running graph…", expanded=True)
    progress_area = st.empty()

    try:
        for kind, node_name, state_snapshot in run_graph_once(app, inputs):
            if kind == "update":
                status.write(f"➡️ Node: `{node_name}`")
                summary = extract_progress_summary(state_snapshot)
                progress_area.json(summary)
                log_entry = f"[update:{node_name}] {json.dumps(summary, default=str)}"
                st.session_state["logs"].append(log_entry)

            elif kind == "final":
                st.session_state["last_out"] = state_snapshot
                status.update(label="✅ Done", state="complete", expanded=False)
                st.session_state["logs"].append("[final] Graph completed successfully.")

    except Exception as exc:
        status.update(label="❌ Error", state="error", expanded=True)
        st.error(f"Graph execution failed: {exc}")
        st.session_state["logs"].append(f"[ERROR] {exc}")


# -----------------------------
# Render last result (if any)
# -----------------------------
out = st.session_state.get("last_out")
if out:
    # --- Plan tab ---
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

    # --- Evidence tab ---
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

    # --- Preview tab ---
    with tab_preview:
        st.subheader("Markdown Preview")
        final_md = out.get("final") or ""
        if not final_md:
            st.warning("No final markdown found.")
        else:
            render_markdown_with_local_images(final_md)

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

    # --- Images tab ---
    with tab_images:
        st.subheader("Images")
        specs = out.get("image_specs") or []
        images_dir = get_images_dir()

        if not specs and not images_dir.exists():
            st.info("No images generated for this blog.")
        else:
            if specs:
                st.write("**Image plan:**")
                # Normalize specs for display (may be dicts or ImageSpec objects)
                display_specs = []
                for s in specs:
                    if hasattr(s, "model_dump"):
                        display_specs.append(s.model_dump())
                    else:
                        display_specs.append(s)
                st.json(display_specs)

            if images_dir.exists():
                files = [p for p in images_dir.iterdir() if p.is_file()]
                if not files:
                    st.warning("images/ exists but is empty.")
                else:
                    for p in sorted(files):
                        st.image(str(p), caption=p.name, use_container_width=True)

                z = images_zip(images_dir)
                if z:
                    st.download_button(
                        "⬇️ Download Images (zip)",
                        data=z,
                        file_name="images.zip",
                        mime="application/zip",
                    )

    # --- Logs tab ---
    with tab_logs:
        st.subheader("Logs")
        all_logs = st.session_state.get("logs", [])
        st.text_area(
            "Event log",
            value="\n\n".join(all_logs[-80:]),
            height=520,
        )

else:
    st.info("Enter a topic and click **Generate Blog**.")
