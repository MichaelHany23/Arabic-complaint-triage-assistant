"""Fast blind/assisted Streamlit annotation tool for the 7-hour human labeling sprint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from nuzul.config import REPO_ROOT, load_synthetic_presets, load_taxonomy

st.set_page_config(
    page_title="Nuzul AI — Fast review annotator",
    page_icon=":material/edit_note:",
    layout="centered",
)

tax = load_taxonomy()
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

st.title("Nuzul AI review annotator", icon=":material/edit_note:")
st.caption(
    "Zero-leakage blind test & active training tagger.Gold test files never load LLM pre-labels."
)

available_files = sorted(PROCESSED_DIR.glob("*.jsonl")) if PROCESSED_DIR.is_dir() else []
file_options = [str(p.relative_to(REPO_ROOT)) for p in available_files] + [
    "synthetic_demo_practice (in-memory)"
]

selected_source = st.selectbox("Select split to annotate", file_options)


def _load_records(source_name: str) -> tuple[list[dict[str, Any]], Path | None]:
    if source_name.startswith("synthetic_demo"):
        presets = load_synthetic_presets()[:15]
        recs = [
            {
                "id": p["id"],
                "rating": 2,
                "text": p["text"],
                "labels": [],
                "urgency": "standard",
                "annotated": False,
            }
            for p in presets
        ]
        return recs, None
    target = REPO_ROOT / source_name
    recs = [
        json.loads(line)
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return recs, target


if "annot_source" not in st.session_state or st.session_state["annot_source"] != selected_source:
    recs, target_path = _load_records(selected_source)
    st.session_state["annot_source"] = selected_source
    st.session_state["annot_records"] = recs
    st.session_state["annot_path"] = str(target_path) if target_path else None
    first_unlabeled = next((i for i, r in enumerate(recs) if not r.get("annotated")), 0)
    st.session_state["annot_idx"] = first_unlabeled

records: list[dict[str, Any]] = st.session_state["annot_records"]
done_count = sum(1 for r in records if r.get("annotated"))
total_count = max(len(records), 1)

st.progress(done_count / total_count, text=f"Annotated {done_count} of {len(records)} reviews")

idx = int(st.session_state["annot_idx"])
current = records[idx]

with st.container(border=True):
    with st.container(horizontal=True):
        st.badge(f"Item {idx + 1} / {len(records)}", icon=":material/tag:", color="blue")
        st.badge(f"ID: {current['id']}", color="gray")
        if "rating" in current:
            st.badge(f"Rating: {current['rating']}★", color="orange")
        if current.get("annotated"):
            st.badge("Saved", icon=":material/check_circle:", color="green")
    st.markdown(current["text"], text_alignment="right")

slug_to_label = {
    c.slug: f"[{c.hotkey}] {c.name_en} — {c.name_ar}" for c in tax.categories
}
label_to_slug = {v: k for k, v in slug_to_label.items()}

default_pills = [slug_to_label[s] for s in current.get("labels", []) if s in slug_to_label]

with st.form(key=f"annot_form_{current['id']}"):
    chosen_display = st.pills(
        "Owning departments (leave empty if non-actionable / pure praise)",
        options=list(slug_to_label.values()),
        default=default_pills,
        selection_mode="multi",
    )
    urgency_choice = st.segmented_control(
        "Operational urgency",
        options=["critical", "standard", "digest"],
        default=current.get("urgency", "standard"),
    )

    col_prev, col_zero, col_save = st.columns([1, 1, 2])
    with col_prev:
        go_prev = st.form_submit_button(
            "Previous", icon=":material/arrow_back:", width="stretch"
        )
    with col_zero:
        mark_none = st.form_submit_button(
            "No actionable issue", icon=":material/block:", width="stretch"
        )
    with col_save:
        save_next = st.form_submit_button(
            "Save and next",
            icon=":material/check:",
            type="primary",
            width="stretch",
        )

if go_prev:
    st.session_state["annot_idx"] = max(0, idx - 1)
    st.rerun()

if mark_none or save_next:
    if mark_none:
        current["labels"] = []
        current["urgency"] = "digest"
    else:
        current["labels"] = [label_to_slug[d] for d in (chosen_display or [])]
        current["urgency"] = urgency_choice or "standard"
    current["annotated"] = True

    out_file = st.session_state.get("annot_path")
    if out_file:
        Path(out_file).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
    st.session_state["annot_idx"] = min(len(records) - 1, idx + 1)
    st.rerun()
