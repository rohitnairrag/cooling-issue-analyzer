from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time
from typing import Iterable

import altair as alt
import pandas as pd
import streamlit as st


PACKET_REQUIRED_COLUMNS = {
    "SITE_NAME",
    "SITE_CODE",
    "DEVICE_NAME",
    "MAC_ID",
    "TIME_EVENT_TIME",
    "PACKET_TYPE",
    "ROOM_TEMPERATURE",
    "AC_POWER_STATUS",
    "SETPOINT",
    "RUN_HOURS_5MIN",
    "ENERGY_KWH_5MIN",
    "PUBLISH",
    "ALGO_STATUS",
}

DAY_REQUIRED_COLUMNS = {
    "site_code",
    "site_name",
    "device_name",
    "mac_id",
    "date",
}

REMOTE_PUBLISH_VALUES = {
    "REMOTE",
    "IR USER MODE",
    "INITIAL USER MODE",
    "USERMAXTIME",
}

ALGO_PUBLISH_VALUES = {
    "ALGO_V3",
    "TEMP<TLOWER",
    "TEMP>DEADBAND",
    "FANMAXTIME",
    "INITIAL FAN MODE",
    "PC_OFF_TO_ON",
    "LOCK_MODE_INACTIVE",
    "OFFLINE_TEMP",
}

SYSTEM_INSTALL_PUBLISH_VALUES = {"AUTO", "IP", "IS"}


@dataclass(frozen=True)
class Diagnosis:
    label: str
    tone: str
    reason: str


def configure_page() -> None:
    alt.data_transformers.disable_max_rows()
    st.set_page_config(
        page_title="Cooling Issue Analyzer",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        :root {
            --ok: #1b7f5c;
            --warn: #b7791f;
            --bad: #b42318;
            --ink: #172033;
            --muted: #667085;
            --line: #d0d5dd;
            --panel: #f8fafc;
        }
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }
        h1, h2, h3 {
            letter-spacing: 0;
        }
        .app-title {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            border-bottom: 1px solid var(--line);
            padding-bottom: 0.85rem;
            margin-bottom: 1rem;
        }
        .app-title h1 {
            font-size: 1.65rem;
            margin: 0;
            color: var(--ink);
        }
        .app-subtitle {
            color: var(--muted);
            margin-top: 0.25rem;
            font-size: 0.95rem;
        }
        .upload-wait {
            border: 1px dashed #98a2b3;
            background: #f9fafb;
            padding: 1.6rem;
            border-radius: 8px;
            color: var(--muted);
        }
        .status-card {
            border: 1px solid var(--line);
            background: white;
            border-radius: 8px;
            padding: 1rem 1.1rem;
            min-height: 138px;
        }
        .status-card h2 {
            margin: 0 0 0.4rem 0;
            font-size: 1.35rem;
        }
        .status-ok h2 { color: var(--ok); }
        .status-warn h2 { color: var(--warn); }
        .status-bad h2 { color: var(--bad); }
        .status-muted h2 { color: var(--muted); }
        .status-card p {
            color: #344054;
            margin: 0.2rem 0 0 0;
            line-height: 1.45;
        }
        .detected-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.8rem 0 1rem;
        }
        .detected-item {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.85rem;
            background: var(--panel);
        }
        .detected-label {
            color: var(--muted);
            font-size: 0.82rem;
            margin-bottom: 0.2rem;
        }
        .detected-value {
            color: var(--ink);
            font-weight: 650;
            font-size: 1rem;
            overflow-wrap: anywhere;
        }
        @media (max-width: 900px) {
            .detected-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 560px) {
            .detected-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def title() -> None:
    st.markdown(
        """
        <div class="app-title">
            <div>
                <h1>Cooling Issue Analyzer</h1>
                <div class="app-subtitle">Upload telemetry, choose the store window, and diagnose AC cooling performance.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def read_csv(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file, low_memory=False)


def missing_columns(df: pd.DataFrame, required: Iterable[str]) -> list[str]:
    return sorted(set(required) - set(df.columns))


def normalize_power_status(series: pd.Series) -> pd.Series:
    return series.astype(str).str.upper().str.strip().isin(["ON", "1", "TRUE"])


def normalize_publish(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.upper().str.strip()
    return normalized.mask(normalized.eq("NAN"))


def classify_intervention(value: str | float) -> str | None:
    if pd.isna(value):
        return None
    if value in REMOTE_PUBLISH_VALUES:
        return "Remote/User"
    if value in ALGO_PUBLISH_VALUES:
        return "Algo"
    if value in SYSTEM_INSTALL_PUBLISH_VALUES:
        return "Ignore"
    return None


def clean_packet_data(packet_df: pd.DataFrame) -> pd.DataFrame:
    df = packet_df.copy()
    df["event_time"] = pd.to_datetime(df["TIME_EVENT_TIME"], errors="coerce")
    df["event_date"] = pd.to_datetime(df["EVENT_DATE"], errors="coerce").dt.date if "EVENT_DATE" in df.columns else df["event_time"].dt.date

    numeric_cols = [
        "ROOM_TEMPERATURE",
        "SETPOINT",
        "RUN_HOURS_5MIN",
        "ENERGY_KWH_5MIN",
        "ALGO_STATUS",
        "MODE",
        "FAN_SPEED",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["is_ac_on"] = normalize_power_status(df["AC_POWER_STATUS"])
    df["publish_norm"] = normalize_publish(df["PUBLISH"])
    df["intervention_type"] = df["publish_norm"].map(classify_intervention)
    return df.sort_values("event_time")


def clean_day_data(day_df: pd.DataFrame) -> pd.DataFrame:
    df = day_df.copy()
    df["date_parsed"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    numeric_cols = [
        "min_temp",
        "max_temp",
        "avg_temp",
        "min_setpoint",
        "max_setpoint",
        "avg_setpoint",
        "avg_temp_setpoint_delta",
        "online_energy_kwh",
        "online_runtime_hours",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def apply_store_hours(df: pd.DataFrame, open_time: time, close_time: time) -> pd.DataFrame:
    result = df.copy()
    event_times = result["event_time"].dt.time

    if open_time <= close_time:
        within_hours = (event_times >= open_time) & (event_times <= close_time)
    else:
        within_hours = (event_times >= open_time) | (event_times <= close_time)

    result["is_store_open"] = within_hours
    return result


def telemetry_subset(packet_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "DEVICE_NAME",
        "MAC_ID",
        "event_time",
        "ROOM_TEMPERATURE",
        "SETPOINT",
        "AC_POWER_STATUS",
        "RUN_HOURS_5MIN",
        "ENERGY_KWH_5MIN",
    ]
    existing = [col for col in cols if col in packet_df.columns]
    df = packet_df[packet_df["PACKET_TYPE"].eq("v1DP")].copy()
    df = df.dropna(subset=["event_time", "ROOM_TEMPERATURE", "SETPOINT"])
    df = df.drop_duplicates(subset=existing)
    df["temp_setpoint_delta"] = df["ROOM_TEMPERATURE"] - df["SETPOINT"]
    df["runtime_when_on"] = df["RUN_HOURS_5MIN"].where(df["is_ac_on"], 0).fillna(0)
    df["energy_when_on"] = df["ENERGY_KWH_5MIN"].where(df["is_ac_on"], 0).fillna(0)
    return df.sort_values("event_time")


def intervention_subset(packet_df: pd.DataFrame) -> pd.DataFrame:
    events = packet_df[
        packet_df["PACKET_TYPE"].eq("v1DATA_AC")
        & packet_df["intervention_type"].isin(["Remote/User", "Algo"])
    ].copy()
    events = events.dropna(subset=["event_time"])
    return events.sort_values("event_time")


def create_intervention_bursts(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    grouped = events.copy()
    grouped["gap_min"] = grouped.groupby("intervention_type")["event_time"].diff().dt.total_seconds().div(60)
    grouped["new_burst"] = (
        grouped["gap_min"].isna()
        | grouped["gap_min"].gt(2)
        | grouped["intervention_type"].ne(grouped["intervention_type"].shift())
    )
    grouped["burst_id"] = grouped["new_burst"].cumsum()
    bursts = (
        grouped.groupby(["burst_id", "intervention_type"], as_index=False)
        .agg(
            start=("event_time", "min"),
            end=("event_time", "max"),
            raw_rows=("event_time", "size"),
            publish_values=("publish_norm", lambda s: ", ".join(sorted(s.dropna().unique()))),
            min_setpoint=("SETPOINT", "min"),
            max_setpoint=("SETPOINT", "max"),
            final_setpoint=("SETPOINT", "last"),
            final_power=("AC_POWER_STATUS", "last"),
            final_fan=("FAN_SPEED", "last"),
        )
        .sort_values("start")
    )
    bursts["duration_sec"] = (bursts["end"] - bursts["start"]).dt.total_seconds()
    return bursts


def filter_selected_data(
    packet_df: pd.DataFrame,
    site: str,
    device: str,
    analysis_day: date,
    open_time: time,
    close_time: time,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selected = packet_df[
        packet_df["SITE_NAME"].eq(site)
        & packet_df["DEVICE_NAME"].eq(device)
        & packet_df["event_time"].dt.date.eq(analysis_day)
    ].copy()
    selected = apply_store_hours(selected, open_time, close_time)
    telemetry = telemetry_subset(selected)
    interventions = intervention_subset(selected)
    bursts = create_intervention_bursts(interventions)
    return selected, telemetry, bursts


def find_bad_episodes(telemetry: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
    focus = telemetry.dropna(subset=["event_time", "temp_setpoint_delta"]).copy().sort_values("event_time")
    focus["bad"] = focus["is_store_open"] & focus["is_ac_on"] & focus["temp_setpoint_delta"].gt(threshold)
    gap_min = focus["event_time"].diff().dt.total_seconds().div(60).fillna(999)
    focus["episode_group"] = (
        (~focus["bad"])
        | (~focus["bad"].shift(fill_value=False))
        | gap_min.gt(7)
    ).cumsum()
    episodes = (
        focus[focus["bad"]]
        .groupby("episode_group")
        .agg(
            start=("event_time", "min"),
            end=("event_time", "max"),
            rows=("event_time", "size"),
            avg_delta=("temp_setpoint_delta", "mean"),
            max_delta=("temp_setpoint_delta", "max"),
            avg_temp=("ROOM_TEMPERATURE", "mean"),
            avg_setpoint=("SETPOINT", "mean"),
            runtime_min=("runtime_when_on", "sum"),
            energy_kwh=("energy_when_on", "sum"),
        )
        .reset_index(drop=True)
    )
    if episodes.empty:
        return episodes
    episodes["duration_min"] = (episodes["end"] - episodes["start"]).dt.total_seconds().div(60) + 5
    return episodes.sort_values("duration_min", ascending=False)


def daily_summary(telemetry: pd.DataFrame) -> pd.DataFrame:
    if telemetry.empty:
        return pd.DataFrame()
    store_open = telemetry[telemetry["is_store_open"]].copy()
    if store_open.empty:
        return pd.DataFrame()
    summary = (
        store_open.groupby(store_open["event_time"].dt.date)
        .agg(
            rows=("event_time", "size"),
            first=("event_time", "min"),
            last=("event_time", "max"),
            ac_on_rows=("is_ac_on", "sum"),
            avg_temp=("ROOM_TEMPERATURE", "mean"),
            avg_setpoint=("SETPOINT", "mean"),
            avg_delta=("temp_setpoint_delta", "mean"),
            max_delta=("temp_setpoint_delta", "max"),
            runtime_hours=("runtime_when_on", lambda s: s.sum() / 60),
            energy_kwh=("energy_when_on", "sum"),
            bad_2_5_rows=("temp_setpoint_delta", lambda s: 0),
        )
        .reset_index(names="date")
    )
    bad_counts = (
        store_open.groupby(store_open["event_time"].dt.date)
        .apply(
            lambda g: pd.Series(
                {
                    "bad_2_5_rows": int((g["is_ac_on"] & g["temp_setpoint_delta"].gt(2.5)).sum()),
                    "bad_3_rows": int((g["is_ac_on"] & g["temp_setpoint_delta"].gt(3)).sum()),
                    "bad_4_rows": int((g["is_ac_on"] & g["temp_setpoint_delta"].gt(4)).sum()),
                }
            ),
            include_groups=False,
        )
        .reset_index(names="date")
    )
    summary = summary.drop(columns=["bad_2_5_rows"]).merge(bad_counts, on="date")
    summary["bad_3_pct_when_ac_on"] = (
        summary["bad_3_rows"].div(summary["ac_on_rows"].replace(0, pd.NA)).mul(100)
    )
    return summary.sort_values("date")


def diagnose(telemetry: pd.DataFrame, episodes: pd.DataFrame) -> Diagnosis:
    focus = telemetry[telemetry["is_store_open"] & telemetry["is_ac_on"]].copy()
    if focus.empty:
        return Diagnosis(
            "Insufficient Data",
            "muted",
            "There are no telemetry rows where the store is open and AC_POWER_STATUS is ON for the selected period.",
        )

    bad_2_5_pct = focus["temp_setpoint_delta"].gt(2.5).mean() * 100
    bad_3_pct = focus["temp_setpoint_delta"].gt(3.0).mean() * 100
    bad_2_5_hours = focus.loc[focus["temp_setpoint_delta"].gt(2.5), "runtime_when_on"].sum() / 60
    bad_3_hours = focus.loc[focus["temp_setpoint_delta"].gt(3.0), "runtime_when_on"].sum() / 60
    max_delta = focus["temp_setpoint_delta"].max()
    runtime_hours = focus["runtime_when_on"].sum() / 60
    longest = 0 if episodes.empty else episodes["duration_min"].max()

    if max_delta > 4 and longest >= 60:
        label = "Severe Cooling Issue"
        tone = "bad"
    elif max_delta > 3 and longest >= 45:
        label = "Moderate Cooling Issue"
        tone = "bad"
    elif max_delta > 2.5 and longest >= 30:
        label = "Possible Cooling Issue"
        tone = "warn"
    else:
        label = "No Cooling Issue"
        tone = "ok"

    reason = (
        f"During store-open AC ON periods, runtime was {runtime_hours:.1f}h. "
        f"{bad_3_hours:.1f}h ({bad_3_pct:.1f}% of rows) were above setpoint by more than 3C, "
        f"{bad_2_5_hours:.1f}h ({bad_2_5_pct:.1f}% of rows) were above by more than 2.5C, "
        f"max gap was {max_delta:.1f}C, and the longest >3C episode was {longest:.0f} minutes."
    )
    return Diagnosis(label, tone, reason)


def detected_summary(packet_df: pd.DataFrame, day_df: pd.DataFrame) -> None:
    packet_dates = packet_df["event_time"].dropna().dt.date
    day_dates = day_df["date_parsed"].dropna()
    site_count = packet_df["SITE_NAME"].nunique(dropna=True)
    device_count = packet_df["DEVICE_NAME"].nunique(dropna=True)
    st.markdown(
        f"""
        <div class="detected-grid">
            <div class="detected-item"><div class="detected-label">Sites</div><div class="detected-value">{site_count}</div></div>
            <div class="detected-item"><div class="detected-label">ACs</div><div class="detected-value">{device_count}</div></div>
            <div class="detected-item"><div class="detected-label">Packet Dates</div><div class="detected-value">{packet_dates.min()} to {packet_dates.max()}</div></div>
            <div class="detected-item"><div class="detected-label">Day-Level Dates</div><div class="detected-value">{day_dates.min()} to {day_dates.max()}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_row(telemetry: pd.DataFrame, bursts: pd.DataFrame, episodes: pd.DataFrame) -> None:
    focus = telemetry[telemetry["is_store_open"] & telemetry["is_ac_on"]].copy()
    runtime_hours = focus["runtime_when_on"].sum() / 60 if not focus.empty else 0
    bad_duration = episodes["duration_min"].sum() / 60 if not episodes.empty else 0
    max_delta = focus["temp_setpoint_delta"].max() if not focus.empty else 0
    energy = focus["energy_when_on"].sum() if not focus.empty else 0
    remote_count = int(bursts["intervention_type"].eq("Remote/User").sum()) if not bursts.empty else 0
    algo_count = int(bursts["intervention_type"].eq("Algo").sum()) if not bursts.empty else 0

    cols = st.columns(6)
    cols[0].metric("AC ON Runtime", f"{runtime_hours:.1f}h")
    cols[1].metric("Bad Cooling", f"{bad_duration:.1f}h")
    cols[2].metric("Max Gap", f"{max_delta:.1f}C")
    cols[3].metric("Remote/User", remote_count)
    cols[4].metric("Algo", algo_count)
    cols[5].metric("Energy", f"{energy:.2f} kWh")


def temperature_chart(telemetry: pd.DataFrame) -> alt.Chart:
    room_data = telemetry[["event_time", "ROOM_TEMPERATURE"]].copy()
    room_data = room_data.rename(columns={"ROOM_TEMPERATURE": "Temperature"})
    room_data["Metric"] = "Room Temperature"
    room_data["Segment"] = "room"

    setpoint_source = telemetry[["event_time", "SETPOINT", "is_ac_on"]].copy().sort_values("event_time")
    setpoint_source["gap_min"] = setpoint_source["event_time"].diff().dt.total_seconds().div(60)
    setpoint_source["new_segment"] = (
        setpoint_source["is_ac_on"]
        & (
            ~setpoint_source["is_ac_on"].shift(fill_value=False)
            | setpoint_source["gap_min"].gt(7)
        )
    )
    setpoint_source["ac_on_segment"] = setpoint_source["new_segment"].cumsum()
    setpoint_data = setpoint_source.loc[
        setpoint_source["is_ac_on"], ["event_time", "SETPOINT", "ac_on_segment"]
    ].copy()
    setpoint_data = setpoint_data.rename(columns={"SETPOINT": "Temperature"})
    setpoint_data["Metric"] = "Setpoint (AC ON)"
    setpoint_data["Segment"] = "setpoint_" + setpoint_data["ac_on_segment"].astype(str)

    chart_data = pd.concat(
        [
            room_data[["event_time", "Temperature", "Metric", "Segment"]],
            setpoint_data[["event_time", "Temperature", "Metric", "Segment"]],
        ],
        ignore_index=True,
    )

    return (
        alt.Chart(chart_data)
        .mark_line(point=False, strokeWidth=2.5)
        .encode(
            x=alt.X(
                "event_time:T",
                title="Time",
                axis=alt.Axis(format="%H:%M", labelAngle=0),
            ),
            y=alt.Y("Temperature:Q", title="Temperature (C)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(domain=["Room Temperature", "Setpoint (AC ON)"], range=["#1f77b4", "#d62728"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            detail="Segment:N",
            tooltip=["event_time:T", "Metric:N", alt.Tooltip("Temperature:Q", format=".2f")],
        )
        .properties(height=420)
    )


def data_quality(packet_df: pd.DataFrame, telemetry: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = (
        packet_df.isna()
        .mean()
        .mul(100)
        .round(2)
        .reset_index()
        .rename(columns={"index": "column", 0: "missing_pct"})
        .sort_values("missing_pct", ascending=False)
    )
    packet_types = (
        packet_df["PACKET_TYPE"]
        .value_counts(dropna=False)
        .rename_axis("packet_type")
        .reset_index(name="rows")
    )
    duplicate_count = telemetry.duplicated(
        subset=[
            "DEVICE_NAME",
            "MAC_ID",
            "event_time",
            "ROOM_TEMPERATURE",
            "SETPOINT",
            "RUN_HOURS_5MIN",
            "ENERGY_KWH_5MIN",
        ]
    ).sum()
    st.caption(f"Duplicate telemetry rows remaining after cleaning: {duplicate_count}")
    return missing, packet_types


def main() -> None:
    configure_page()
    title()

    with st.sidebar:
        st.header("Upload")
        packet_file = st.file_uploader("Packet-level CSV", type=["csv"])
        day_file = st.file_uploader("Day-level CSV", type=["csv"])

    if packet_file is None or day_file is None:
        st.markdown(
            """
            <div class="upload-wait">
                <strong>Waiting for data</strong><br>
                Upload both datasets first. Site, AC, and date controls will appear after the app reads the files.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    try:
        raw_packet = read_csv(packet_file)
        raw_day = read_csv(day_file)
    except Exception as exc:
        st.error(f"Could not read uploaded files: {exc}")
        return

    packet_missing = missing_columns(raw_packet, PACKET_REQUIRED_COLUMNS)
    day_missing = missing_columns(raw_day, DAY_REQUIRED_COLUMNS)
    if packet_missing or day_missing:
        if packet_missing:
            st.error(f"Packet-level file is missing required columns: {', '.join(packet_missing)}")
        if day_missing:
            st.error(f"Day-level file is missing required columns: {', '.join(day_missing)}")
        return

    packet = clean_packet_data(raw_packet)
    day = clean_day_data(raw_day)

    st.success("Data loaded successfully")
    detected_summary(packet, day)

    site_options = sorted(packet["SITE_NAME"].dropna().unique())
    selected_site = site_options[0]
    site_devices = sorted(packet[packet["SITE_NAME"].eq(selected_site)]["DEVICE_NAME"].dropna().unique())
    min_date = packet["event_time"].dropna().dt.date.min()
    max_date = packet["event_time"].dropna().dt.date.max()

    with st.sidebar:
        st.header("Analysis Setup")
        selected_site = st.selectbox("Site", site_options)
        site_devices = sorted(packet[packet["SITE_NAME"].eq(selected_site)]["DEVICE_NAME"].dropna().unique())
        selected_device = st.selectbox("AC / Device", site_devices)
        selected_day = st.date_input("Analysis day", value=max_date, min_value=min_date, max_value=max_date)

        st.header("Store Hours")
        open_time = st.time_input("Opening time", value=time(10, 0))
        close_time = st.time_input("Closing time", value=time(21, 30))
        analyze = st.button("Analyze", type="primary", use_container_width=True)

    if not analyze:
        st.info("Choose the site, AC, analysis day, and store hours, then click Analyze.")
        return

    _, telemetry, bursts = filter_selected_data(
        packet,
        selected_site,
        selected_device,
        selected_day,
        open_time,
        close_time,
    )

    if telemetry.empty:
        st.error("No v1DP telemetry rows found for the selected filters.")
        return

    episodes = find_bad_episodes(telemetry, threshold=3.0)
    diagnosis = diagnose(telemetry, episodes)

    st.markdown(
        f"""
        <div class="status-card status-{diagnosis.tone}">
            <h2>{diagnosis.label}</h2>
            <p>{diagnosis.reason}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    kpi_row(telemetry, bursts, episodes)

    st.subheader(f"Temperature and Setpoint Behavior: {selected_day}")
    st.altair_chart(temperature_chart(telemetry), use_container_width=True)
    st.caption(
        "Verdict metrics use only store-open rows where AC_POWER_STATUS is ON. "
        "Room temperature is shown for the selected day; setpoint is plotted only when AC_POWER_STATUS is ON."
    )

    overview_tab, daily_tab, intervention_tab, quality_tab = st.tabs(
        ["Overview", "Daily Analysis", "Interventions", "Data Quality"]
    )

    with overview_tab:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Worst Cooling Episodes")
            if episodes.empty:
                st.write("No >3C store-open AC ON episodes detected.")
            else:
                st.dataframe(
                    episodes[
                        [
                            "start",
                            "end",
                            "duration_min",
                            "avg_delta",
                            "max_delta",
                            "avg_temp",
                            "avg_setpoint",
                            "runtime_min",
                            "energy_kwh",
                        ]
                    ].round(2),
                    use_container_width=True,
                    hide_index=True,
                )
        with c2:
            st.subheader("Selected Dataset")
            st.write(
                {
                    "site": selected_site,
                    "device": selected_device,
                    "analysis_day": str(selected_day),
                    "store_open": str(open_time),
                    "store_close": str(close_time),
                    "telemetry_rows": len(telemetry),
                    "remote_algo_bursts": len(bursts),
                }
            )

    with daily_tab:
        daily = daily_summary(telemetry)
        if daily.empty:
            st.write("No store-open telemetry rows found for daily analysis.")
        else:
            st.dataframe(daily.round(2), use_container_width=True, hide_index=True)
            daily_chart = (
                alt.Chart(daily)
                .mark_bar(color="#b42318")
                .encode(
                    x=alt.X("date:T", title="Date"),
                    y=alt.Y("bad_3_pct_when_ac_on:Q", title="% AC ON rows with delta > 3C"),
                    tooltip=[
                        "date:T",
                        alt.Tooltip("bad_3_pct_when_ac_on:Q", format=".1f"),
                        alt.Tooltip("runtime_hours:Q", format=".2f"),
                        alt.Tooltip("max_delta:Q", format=".2f"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(daily_chart, use_container_width=True)

    with intervention_tab:
        if bursts.empty:
            st.write("No remote/user or algo interventions found. System/install events are ignored.")
        else:
            st.dataframe(
                bursts[
                    [
                        "intervention_type",
                        "start",
                        "end",
                        "raw_rows",
                        "publish_values",
                        "min_setpoint",
                        "max_setpoint",
                        "final_setpoint",
                        "final_power",
                        "final_fan",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
            burst_counts = bursts["intervention_type"].value_counts().reset_index()
            burst_counts.columns = ["intervention_type", "bursts"]
            burst_chart = (
                alt.Chart(burst_counts)
                .mark_bar(color="#087f5b")
                .encode(
                    x=alt.X("intervention_type:N", title="Intervention Type"),
                    y=alt.Y("bursts:Q", title="Bursts"),
                    tooltip=["intervention_type:N", "bursts:Q"],
                )
                .properties(height=260)
            )
            st.altair_chart(burst_chart, use_container_width=True)

    with quality_tab:
        missing, packet_types = data_quality(packet, telemetry)
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Packet Types")
            st.dataframe(packet_types, use_container_width=True, hide_index=True)
        with c2:
            st.subheader("Highest Missingness")
            st.dataframe(missing.head(20), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
