"""High-velocity native-hotkey Streamlit annotation console for Nuzul AI (Days 2–4 sprint).

Keyboard workflow (zero mouse needed):
- Keys 1..6 : Toggle departments (Housekeeping, Maintenance, Front Desk, F&B, Facilities/IT, Digest)
- Key U     : Cycle operational urgency (standard -> critical -> digest)
- Key 0     : Mark 'No actionable issue' (all 0, digest) & advance immediately
- Enter     : Save current tags & advance to next review
- Left/Right: Navigate previous / next review without overwriting
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nuzul.config import REPO_ROOT, load_synthetic_presets, load_taxonomy

st.set_page_config(
    page_title="Nuzul AI — High-speed hotkey annotator",
    page_icon=":material/keyboard:",
    layout="centered",
)

tax = load_taxonomy()
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

ORDERED_STAGE_FILES = (
    "pilot_50.jsonl",
    "gold_test_blind.jsonl",
    "calibration_val.jsonl",
    "train_active.jsonl",
    "self_consistency_50.jsonl",
)


def _discover_sources() -> list[str]:
    found: list[str] = []
    if PROCESSED_DIR.is_dir():
        for fname in ORDERED_STAGE_FILES:
            fpath = PROCESSED_DIR / fname
            if fpath.is_file():
                found.append(str(fpath.relative_to(REPO_ROOT)))
        for extra in sorted(PROCESSED_DIR.glob("*.jsonl")):
            rel = str(extra.relative_to(REPO_ROOT))
            if rel not in found:
                found.append(rel)
    found.append("synthetic_demo_practice (in-memory)")
    return found


def _load_records(source_name: str) -> tuple[list[dict[str, Any]], Path | None]:
    if source_name.startswith("synthetic_demo"):
        presets = load_synthetic_presets()[:15]
        recs = [
            {
                "id": p["id"],
                "split": "synthetic_practice",
                "blind_mode": True,
                "rating": 2,
                "text": p["text"],
                "labels": [],
                "suggested_labels": [],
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


def _sync_draft_from_current() -> None:
    recs: list[dict[str, Any]] = st.session_state["annot_records"]
    idx = int(st.session_state["annot_idx"])
    cur = recs[idx]
    is_blind = bool(cur.get("blind_mode", "blind" in str(cur.get("split", ""))))
    if cur.get("annotated"):
        seed_labels = list(cur.get("labels", []))
    elif not is_blind:
        seed_labels = list(cur.get("suggested_labels", []))
    else:
        seed_labels = []
    st.session_state["draft_labels"] = set(seed_labels)
    st.session_state["draft_urgency"] = str(cur.get("urgency", "standard"))


def _persist_records() -> None:
    out_file = st.session_state.get("annot_path")
    if out_file:
        recs: list[dict[str, Any]] = st.session_state["annot_records"]
        Path(out_file).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8",
        )


st.title("Nuzul AI fast hotkey annotator", icon=":material/keyboard:")

file_options = _discover_sources()
selected_source = st.selectbox("Select labeling stage split", file_options)

if "annot_source" not in st.session_state or st.session_state["annot_source"] != selected_source:
    recs, target_path = _load_records(selected_source)
    st.session_state["annot_source"] = selected_source
    st.session_state["annot_records"] = recs
    st.session_state["annot_path"] = str(target_path) if target_path else None
    st.session_state["session_start_ts"] = time.time()
    st.session_state["session_saved_count"] = 0
    first_unlabeled = next((i for i, r in enumerate(recs) if not r.get("annotated")), 0)
    st.session_state["annot_idx"] = first_unlabeled
    _sync_draft_from_current()

records: list[dict[str, Any]] = st.session_state["annot_records"]
idx = int(st.session_state["annot_idx"])
current = records[idx]
is_blind_split = bool(current.get("blind_mode", "blind" in selected_source or "consistency" in selected_source))

done_count = sum(1 for r in records if r.get("annotated"))
remaining = len(records) - done_count
elapsed_min = max((time.time() - float(st.session_state["session_start_ts"])) / 60.0, 0.05)
sess_saved = int(st.session_state["session_saved_count"])
pace_per_hr = (sess_saved / elapsed_min) * 60.0 if sess_saved > 0 else 0.0
eta_min = (remaining / pace_per_hr) * 60.0 if pace_per_hr > 0 else 0.0

if is_blind_split:
    st.info(
        "Zero pre-labels are loaded in this split to guarantee an unbiased Gold evaluation benchmark.",
        title="Blind evaluation mode active",
        icon=":material/visibility_off:",
    )
else:
    st.success(
        "Editable lexicon pre-suggestions are pre-toggled on clear items. Verify with keys 1–6 and press Enter.",
        title="Active-assisted training mode",
        icon=":material/bolt:",
    )

with st.container(horizontal=True):
    st.metric("Completed", f"{done_count} / {len(records)}", border=True)
    st.metric("Session pace", f"{pace_per_hr:.0f} / hr" if sess_saved else "—", border=True)
    st.metric("Est. split ETA", f"{eta_min:.0f} min" if pace_per_hr > 0 else "—", border=True)

st.progress(done_count / max(len(records), 1))

with st.container(border=True):
    with st.container(horizontal=True):
        st.badge(f"Review {idx + 1} of {len(records)}", icon=":material/tag:", color="blue")
        st.badge(f"ID: {current['id']}", color="gray")
        if "rating" in current:
            st.badge(f"Booking rating: {current['rating']}★", color="orange")
        if current.get("annotated"):
            st.badge("Annotated", icon=":material/check_circle:", color="green")
        elif not is_blind_split and current.get("suggested_labels"):
            st.badge("Pre-suggested", icon=":material/auto_awesome:", color="violet")

    st.markdown(f"### {current['text']}", text_alignment="right")

draft_set: set[str] = st.session_state["draft_labels"]
draft_urg: str = st.session_state["draft_urgency"]

st.caption("Press number keys `1`–`6` to toggle owning departments:")
grid_cols = st.columns(2)
for pos, cat in enumerate(tax.categories):
    is_on = cat.slug in draft_set
    btn_type = "primary" if is_on else "secondary"
    btn_icon = ":material/check_box:" if is_on else ":material/check_box_outline_blank:"
    with grid_cols[pos % 2]:
        if st.button(
            f"[{cat.hotkey}] {cat.name_en} · {cat.name_ar}",
            key=f"dept_btn_{cat.slug}",
            type=btn_type,
            icon=btn_icon,
            shortcut=cat.hotkey,
            width="stretch",
        ):
            if is_on:
                draft_set.remove(cat.slug)
            else:
                draft_set.add(cat.slug)
            st.rerun()

URG_CYCLE = ("standard", "critical", "digest")
urg_colors = {"critical": "red", "standard": "blue", "digest": "gray"}

with st.container(horizontal=True, vertical_alignment="center"):
    if st.button(
        f"Cycle urgency [U]: {draft_urg.upper()}",
        key="cycle_urg_btn",
        icon=":material/priority_high:",
        shortcut="U",
    ):
        next_u = URG_CYCLE[(URG_CYCLE.index(draft_urg) + 1) % len(URG_CYCLE)]
        st.session_state["draft_urgency"] = next_u
        st.rerun()

    st.badge(f"Urgency: {draft_urg}", color=urg_colors.get(draft_urg, "blue"))
    if draft_set:
        active_text = ", ".join(tax.by_slug[s].name_en for s in tax.slugs if s in draft_set)
        st.badge(f"Active: {active_text}", icon=":material/check:", color="green")
    else:
        st.badge("Active: None (non-actionable)", color="gray")

nav_prev, nav_zero, nav_save, nav_next = st.columns([1.0, 1.4, 1.8, 1.0])

with nav_prev:
    if st.button(
        "Prev",
        key="btn_prev",
        icon=":material/arrow_back:",
        shortcut="Left",
        width="stretch",
    ):
        st.session_state["annot_idx"] = max(0, idx - 1)
        _sync_draft_from_current()
        st.rerun()

with nav_zero:
    if st.button(
        "No issue [0]",
        key="btn_zero",
        icon=":material/block:",
        shortcut="0",
        width="stretch",
    ):
        current["labels"] = []
        current["urgency"] = "digest"
        current["annotated"] = True
        st.session_state["session_saved_count"] = sess_saved + 1
        _persist_records()
        st.session_state["annot_idx"] = min(len(records) - 1, idx + 1)
        _sync_draft_from_current()
        st.rerun()

with nav_save:
    if st.button(
        "Save & next [Enter]",
        key="btn_save",
        type="primary",
        icon=":material/done_all:",
        shortcut="Enter",
        width="stretch",
    ):
        ordered_labels = [s for s in tax.slugs if s in draft_set]
        final_urg = "digest" if not ordered_labels else draft_urg
        current["labels"] = ordered_labels
        current["urgency"] = final_urg
        current["annotated"] = True
        st.session_state["session_saved_count"] = sess_saved + 1
        _persist_records()
        st.session_state["annot_idx"] = min(len(records) - 1, idx + 1)
        _sync_draft_from_current()
        st.rerun()

with nav_next:
    if st.button(
        "Skip",
        key="btn_skip",
        icon=":material/arrow_forward:",
        shortcut="Right",
        width="stretch",
    ):
        st.session_state["annot_idx"] = min(len(records) - 1, idx + 1)
        _sync_draft_from_current()
        st.rerun()

if remaining > 0 and st.button(
    "Jump to next unlabeled review",
    key="btn_jump_unlabeled",
    icon=":material/fast_forward:",
    type="tertiary",
):
    nxt = next((i for i, r in enumerate(records) if not r.get("annotated")), idx)
    st.session_state["annot_idx"] = nxt
    _sync_draft_from_current()
    st.rerun()

with st.expander("Quick decision-boundary cheat sheet", icon=":material/menu_book:"):
    st.markdown(
        "- **Praise + complaint mixed:** Tag only the defect team(s), never praise.\n"
        "- **Pure praise / `'لا شيء'` / vague rant:** Press `0` (`No issue`).\n"
        "- **Leak/plumbing + wet carpet/sewage smell:** Tag both `2` (Maintenance) and `1` (Housekeeping).\n"
        "- **Price / value / distance only:** Tag `6` (GM & Revenue Digest).\n"
        "- Full guide: `docs/annotation_guide.md`."
    )
