"""Streamlit dashboard for monitoring smart waste sorting and bin fill levels."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st
import yaml

DEFAULT_CONFIG_PATH = Path("config/settings.yaml")


def load_dashboard_config() -> dict[str, Any]:
    """Load settings from `config/settings.yaml`."""
    cfg_path = Path(os.getenv("CONFIG_PATH", str(DEFAULT_CONFIG_PATH)))
    with cfg_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def fetch_json(base_url: str, path: str, params: dict[str, Any] | None = None) -> Any:
    """Perform a GET request against the FastAPI backend."""
    response = requests.get(f"{base_url}{path}", params=params, timeout=5.0)
    response.raise_for_status()
    return response.json()


def post_correction(base_url: str, event_id: int, corrected_class: str, note: str) -> dict[str, Any]:
    """Submit a label correction for an existing sorting event."""
    payload: dict[str, Any] = {"corrected_class": corrected_class}
    if note.strip():
        payload["note"] = note.strip()
    response = requests.post(
        f"{base_url}/events/{event_id}/correction",
        json=payload,
        timeout=5.0,
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    """Render the Streamlit monitoring dashboard."""
    st.set_page_config(page_title="Smart Waste Segregation Dashboard", layout="wide")
    settings = load_dashboard_config()
    base_url = os.getenv("API_URL", str(settings["api"]["base_url"])).rstrip("/")

    st.title("Smart Waste Segregation Dashboard")
    st.info(settings["project"]["sanitary_waste_note"])

    try:
        stats = fetch_json(base_url, "/stats")
    except requests.RequestException as exc:
        st.error(
            f"Could not connect to backend API at `{base_url}` ({exc}). "
            "Start it with `uvicorn backend.app:app --reload`."
        )
        return

    # KPI overview
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Items Sorted", stats["total_events"])
    col2.metric("Reject Rate", f"{stats['reject_rate'] * 100:.1f}%")
    col3.metric("Avg Confidence", f"{stats['average_confidence'] * 100:.1f}%")
    match_text = (
        f"{stats['correction_match_rate'] * 100:.1f}%"
        if stats["correction_match_rate"] is not None
        else "N/A"
    )
    col4.metric("Corrections Logged", stats["correction_count"], f"Model match: {match_text}")

    # Bin fill levels
    st.subheader("Bin Fill Levels")
    bin_cols = st.columns(max(1, len(stats["bins"])))
    alert_labels = {"ok": "OK", "warning": "Warning", "full": "FULL"}
    for col, bin_info in zip(bin_cols, stats["bins"], strict=False):
        with col:
            pct = float(bin_info["fill_level_pct"])
            alert = bin_info["alert_level"]
            st.markdown(f"**{bin_info['name']}** — `{alert_labels.get(alert, alert)}`")
            st.progress(min(max(pct / 100.0, 0.0), 1.0))
            distance = bin_info.get("distance_cm")
            dist_text = f"{distance:.1f} cm" if distance is not None else "no reading"
            st.caption(f"{pct:.1f}% full (distance: {dist_text})")

    # Charts
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("Events by Bin")
        bin_df = pd.DataFrame(
            [{"bin": k, "count": v} for k, v in stats["events_by_bin"].items()]
        ).set_index("bin")
        st.bar_chart(bin_df)

    with chart_right:
        st.subheader("Events by Predicted Class")
        class_df = pd.DataFrame(
            [{"class": k, "count": v} for k, v in stats["events_by_class"].items()]
        ).set_index("class")
        st.bar_chart(class_df)

    if stats["daily_counts"]:
        st.subheader("Daily Sorting Activity")
        daily_df = pd.DataFrame(stats["daily_counts"]).set_index("date")
        st.line_chart(daily_df)

    # Recent events & filtering
    st.subheader("Recent Sorting Events")
    filter_col1, filter_col2, filter_col3 = st.columns(3)
    selected_bin = filter_col1.selectbox("Filter by Bin", ["all", *settings["bins"]])
    selected_class = filter_col2.selectbox("Filter by Class", ["all", *settings["classes"]])
    rejected_only = filter_col3.checkbox("Rejected only", value=False)

    params: dict[str, Any] = {"limit": 100, "offset": 0, "rejected_only": rejected_only}
    if selected_bin != "all":
        params["bin"] = selected_bin
    if selected_class != "all":
        params["predicted_class"] = selected_class

    events_payload = fetch_json(base_url, "/events", params=params)
    items = events_payload.get("items", [])

    if not items:
        st.write("No sorting events match the current filters.")
    else:
        events_df = pd.DataFrame(items)[
            [
                "id",
                "timestamp",
                "predicted_class",
                "confidence",
                "assigned_bin",
                "frames_averaged",
                "corrected_class",
                "corrected_bin",
                "is_simulated",
            ]
        ]
        st.dataframe(events_df, use_container_width=True, hide_index=True)

        # Inline label correction workflow
        st.subheader("Submit Label Correction")
        event_ids = [int(item["id"]) for item in items]
        with st.form("correction_form"):
            c1, c2 = st.columns(2)
            chosen_id = c1.selectbox("Event ID", event_ids)
            chosen_class = c2.selectbox("Corrected Class", settings["classes"])
            note = st.text_input("Note (optional)", placeholder="e.g., foil-lined wrapper")
            submitted = st.form_submit_button("Save Correction")
            if submitted:
                try:
                    updated = post_correction(base_url, chosen_id, chosen_class, note)
                    st.success(
                        f"Updated event #{updated['id']} -> class `{updated['corrected_class']}` "
                        f"(bin `{updated['corrected_bin']}`)."
                    )
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Failed to submit correction: {exc}")


if __name__ == "__main__":
    main()
