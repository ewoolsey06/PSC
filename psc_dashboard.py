import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image, ImageOps

try:  # optional: lets iPhone HEIC photos open even if they're named .jpg
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

st.set_page_config(page_title="Potomac Science Center Live Data Dashboard", layout="wide")

EASTERN_TZ = ZoneInfo("America/New_York")

# ─────────────────────────── CONFIG ───────────────────────────
STATION_NAME = "Potomac Science Center Live Data Dashboard"
DEVICE_SERIAL = "22347755"

# Token lookup order: .streamlit/secrets.toml -> env var -> fallback below.
# Best practice: put TOKEN in secrets.toml / Streamlit Cloud secrets and
# delete the fallback so the token never lands in your repo.
FALLBACK_TOKEN = "4ZZM5QQeXEojfTpCSBvtosqlHORAzjrkDCZnyQwK11ymxNih"

# Sensor location (for the map) and site photos folder (next to this file in the repo)
SENSOR_LAT, SENSOR_LON = 38.65827821707526, -77.2357628110363
PHOTOS_DIR = Path(__file__).parent / "Photos"
THUMB_SIZE = (800, 600)   # every thumbnail is cropped to this same 4:3 size

FETCH_DAYS = 7                      # history pulled from the API
DEFAULT_RANGE = "3 Days"
RANGE_OPTIONS = {
    "24 Hours": timedelta(hours=24),
    "3 Days": timedelta(days=3),
    "7 Days": timedelta(days=7),
}

# Calibration offset for the water depth sensor, in INCHES (added to the
# returned value; converted to feet below). Set to 0 for none.
WATER_DEPTH_OFFSET_IN = 28.1

# Sensor serial numbers for the PSC station (from LI-COR Cloud > Data).
# Anything not listed here falls back to keyword auto-detection.
SENSOR_OVERRIDES = {
    "water_depth":   "22308167-1",   # Water Level - PSC (Sensor Depth, ft)
    "diff_pressure": "22308167-2",   # Diff. Pressure - PSC (psi)
    "water_temp":    "22308167-3",   # Water Temperature - PSC (°F)
    "pressure":      "22308167-4",   # Bar. Pressure - PSC (psi)
    "wind_speed":    "22332680-1",   # Wind Speed - PSC (mph)
    "wind_gust":     "22332680-2",   # Gust Speed - PSC (mph)
    "wind_dir":      "22332680-3",   # Wind Direction - PSC (°)
    "rain":          "22334784-1",   # Precipitation - PSC (Rain, in)
    "rain_acc":      "22334784-2",   # Accumulated Precipitation (in)
    "air_temp":      "22423045-1",   # Air Temperature - PSC (°F)
    "dew_point":     "22423045-3",   # Dew Point - PSC (°F)
    "rh":            "22423045-2",   # RH - PSC (%)
}

# Measurement key -> (display label, default unit, include regex, exclude regex)
# Rules are checked in order against each sensor's label/metadata text.
MEASUREMENTS = {
    "rain_acc":    ("Accumulated Precipitation", "in", r"accum", None),
    "rain":        ("Precipitation",    "in",  r"rain|precip", r"accum"),
    "diff_pressure": ("Diff. Pressure", "psi", r"diff", None),
    "pressure":    ("Bar. Pressure",    "psi", r"pressure|baro", r"diff"),
    "dew_point":   ("Dew Point",        "°F",  r"dew", None),
    "rh":          ("Relative Humidity",               "%",   r"\brh\b|humidity", None),
    "wind_gust":   ("Wind Gust",        "mph", r"gust", None),
    "wind_speed":  ("Wind Speed",       "mph", r"wind\s*speed|windspeed", r"gust"),
    "wind_dir":    ("Wind Direction",   "°",   r"wind\s*dir|winddir|direction", None),
    "water_temp":  ("Water Temperature", "°F", r"water\s*temp", None),
    "air_temp":    ("Air Temperature",  "°F",  r"air\s*temp", None),
    "water_depth": ("Water Depth",      "ft",  r"depth|water\s*level", None),
}

API_DEVICES_URL = "https://api.licor.cloud/v2/devices"
API_DATA_URL = "https://api.licor.cloud/v1/data"
MAX_WORKERS = 2


def get_token() -> str:
    try:
        return st.secrets["TOKEN"]
    except Exception:
        return os.environ.get("LICOR_TOKEN", FALLBACK_TOKEN)


HEADERS = {"Authorization": f"Bearer {get_token()}"}


# ─────────────────────────── DATA LOADING ───────────────────────────
@st.cache_data(ttl=3600)
def fetch_device_meta(serial: str) -> dict:
    """Return {sensor_sn: metadata-text, ...} from the devices endpoint (best effort)."""
    try:
        r = requests.get(API_DEVICES_URL, headers=HEADERS, timeout=30)
        r.raise_for_status()
        devices = r.json().get("devices", [])
    except (requests.RequestException, ValueError):
        return {}

    meta = {}
    for d in devices:
        if str(d.get("deviceSerialNumber")) != serial:
            continue
        for s in d.get("sensors", []) or []:
            sn = next(
                (str(s[k]) for k in ("sensorSerialNumber", "serialNumber", "sensor_sn", "sn") if k in s),
                None,
            )
            text = " ".join(str(v) for v in s.values() if isinstance(v, (str, int, float)))
            if sn:
                meta[sn] = text
    return meta


def fetch_chunk(session, serial, start_utc, end_utc, attempts=4):
    """Fetch one time slice, retrying dropped connections, timeouts, 429s and 5xx errors."""
    params = {
        "loggers": serial,
        "start_date_time": start_utc.strftime("%Y-%m-%d %H:%M:%S"),
        "end_date_time": end_utc.strftime("%Y-%m-%d %H:%M:%S"),
    }
    last_error = "unknown error"
    for attempt in range(attempts):
        try:
            resp = session.get(API_DATA_URL, headers=HEADERS, params=params, timeout=30)
            if resp.status_code == 200:
                return resp.json().get("data", [])
            last_error = f"HTTP {resp.status_code}"
            if resp.status_code != 429 and resp.status_code < 500:
                break  # client error (bad token, etc.): retrying won't help
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = str(exc)
        if attempt < attempts - 1:
            time.sleep(2 ** attempt)  # 1s, 2s, 4s
    raise RuntimeError(f"Data request failed: {last_error}")


@st.cache_data(ttl=300, show_spinner="Loading live data from LI-COR Cloud…")
def load_station_data(serial: str, days: int) -> pd.DataFrame:
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start = end - timedelta(days=days)

    chunks, cur = [], start
    while cur < end:
        nxt = min(cur + timedelta(days=1), end)
        chunks.append((cur, nxt))
        cur = nxt

    def work(c):
        try:
            with requests.Session() as session:  # one session per thread
                return fetch_chunk(session, serial, *c), None
        except (RuntimeError, requests.RequestException) as exc:
            return [], str(exc)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        results = list(pool.map(work, chunks))

    frames, errors = [], []
    for data, err in results:
        if err:
            errors.append(err)
        elif data:
            frames.append(pd.DataFrame(data))

    if not frames:
        out = pd.DataFrame()
        out.attrs["errors"] = errors
        return out

    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(EASTERN_TZ)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"]).drop_duplicates(subset=["sensor_sn", "timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.attrs["errors"] = errors
    return df


# ─────────────────────────── SENSOR CLASSIFICATION ───────────────────────────
def classify_sensors(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Match every sensor_sn in the data to a measurement key."""
    skip_cols = {"timestamp", "value", "sensor_sn"}
    rows = []
    for sn, grp in df.groupby("sensor_sn"):
        first = grp.iloc[0]
        extras = " ".join(
            str(first[c]) for c in df.columns
            if c not in skip_cols and isinstance(first[c], (str, int, float)) and pd.notna(first[c])
        )
        text = f"{meta.get(str(sn), '')} {extras}".lower()
        unit = next((str(first[c]) for c in ("unit", "units") if c in df.columns and pd.notna(first[c])), None)

        key = None
        for k, (_, _, inc, exc) in MEASUREMENTS.items():
            if re.search(inc, text) and not (exc and re.search(exc, text)):
                key = k
                break
        rows.append({"sensor_sn": str(sn), "match": key or "", "unit_api": unit or "", "text": text.strip()})
    return pd.DataFrame(rows)


def resolve_sensor_map(sensors: pd.DataFrame) -> dict:
    """measurement key -> sensor_sn (overrides win; otherwise first match)."""
    mapping = {}
    for _, r in sensors.iterrows():
        if isinstance(r["match"], str) and r["match"] in MEASUREMENTS and r["match"] not in mapping:
            mapping[r["match"]] = r["sensor_sn"]
    mapping.update({k: v for k, v in SENSOR_OVERRIDES.items() if k in MEASUREMENTS})
    return mapping


# ─────────────────────────── HELPERS ───────────────────────────
def unit_for(key: str, sensors: pd.DataFrame, mapping: dict) -> str:
    default = MEASUREMENTS[key][1]
    sn = mapping.get(key)
    if sn is None:
        return default
    row = sensors[sensors["sensor_sn"] == sn]
    if not row.empty and isinstance(row.iloc[0]["unit_api"], str) and row.iloc[0]["unit_api"]:
        return row.iloc[0]["unit_api"]
    return default


def get_series(df, mapping, key) -> pd.Series:
    sn = mapping.get(key)
    if sn is None:
        return pd.Series(dtype=float)
    s = df[df["sensor_sn"] == sn].set_index("timestamp")["value"].sort_index()
    if key == "water_depth" and WATER_DEPTH_OFFSET_IN:
        s = s + WATER_DEPTH_OFFSET_IN / 12.0  # inches -> feet
    return s


def clip_range(s: pd.Series, latest: pd.Timestamp, delta: timedelta) -> pd.Series:
    return s[s.index >= latest - delta] if not s.empty else s


def latest_value(s: pd.Series):
    return (s.iloc[-1], s.index[-1]) if not s.empty else (None, None)


def base_layout(title, y_title, height=320):
    return dict(
        title=title,
        yaxis_title=y_title,
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=20, t=50, b=40),
        hovermode="x unified",
    )


def line_fig(s, name, y_title, color="#005138", title=None, nonnegative=False):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=name,
                             line=dict(color=color, width=1.2)))
    fig.update_layout(**base_layout(name if title is None else title, y_title))
    if nonnegative:
        fig.update_yaxes(rangemode="nonnegative")
    return fig


# ─────────────────────────── WIND ROSE ───────────────────────────
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
SPEED_BINS = [0, 1, 3, 5, 10, float("inf")]
SPEED_LABELS = ["0 - 1", "1 - 3", "3 - 5", "5 - 10", "10+"]
SPEED_COLORS = ["#1f4fa3", "#6fd3f0", "#e8e04a", "#f39c12", "#d62728"]


def windrose_fig(speed: pd.Series, direction: pd.Series, unit: str) -> go.Figure:
    fig = go.Figure()
    if speed.empty or direction.empty:
        fig.update_layout(title="Windrose", height=360, template="plotly_white")
        return fig

    left = speed.rename("spd").reset_index().rename(columns={"index": "timestamp"})
    right = direction.rename("dir").reset_index().rename(columns={"index": "timestamp"})
    left.columns = ["timestamp", "spd"]
    right.columns = ["timestamp", "dir"]
    merged = pd.merge_asof(
        left.sort_values("timestamp"), right.sort_values("timestamp"),
        on="timestamp", tolerance=pd.Timedelta("2min"), direction="nearest",
    ).dropna()
    if merged.empty:
        fig.update_layout(title="Windrose", height=360, template="plotly_white")
        return fig

    merged["sector"] = (((merged["dir"] % 360) + 11.25) % 360 // 22.5).astype(int)
    merged["sbin"] = pd.cut(merged["spd"], bins=SPEED_BINS, labels=SPEED_LABELS, right=False)
    total = len(merged)
    freq = merged.groupby(["sbin", "sector"], observed=False).size().unstack(fill_value=0)
    freq = freq.reindex(columns=range(16), fill_value=0) / total * 100

    for lbl, color in zip(SPEED_LABELS, SPEED_COLORS):
        fig.add_trace(go.Barpolar(
            r=freq.loc[lbl].values, theta=[i * 22.5 for i in range(16)],
            name=f"{lbl} {unit}", marker_color=color, width=22.5,
        ))
    fig.update_layout(
        title="Windrose",
        template="plotly_white", height=360,
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", y=-0.1),
        polar=dict(
            barmode="stack",
            angularaxis=dict(direction="clockwise", rotation=90,
                             tickmode="array", tickvals=[i * 22.5 for i in range(16)],
                             ticktext=COMPASS),
            radialaxis=dict(ticksuffix="%", angle=45),
        ),
    )
    return fig


# ─────────────────────────── PAGE ───────────────────────────
st.title(STATION_NAME)

top_l, top_r = st.columns([4, 1])
with top_l:
    range_label = st.segmented_control(
        "Date range", list(RANGE_OPTIONS), default=DEFAULT_RANGE, selection_mode="single",
    ) or DEFAULT_RANGE
with top_r:
    if st.button("Refresh data"):
        st.cache_data.clear()
        st.rerun()

df = load_station_data(DEVICE_SERIAL, FETCH_DAYS)

load_errors = df.attrs.get("errors", [])
if load_errors:
    load_station_data.clear()  # don't keep an incomplete result cached; retry on the next refresh
    st.warning(
        f"Some data couldn't be loaded from LI-COR Cloud ({load_errors[0]}). "
        "Press Refresh data to try again."
    )

if df.empty:
    st.error("No data returned for this device. Check the serial number and token.")
    st.stop()

meta = fetch_device_meta(DEVICE_SERIAL)
sensors = classify_sensors(df, meta)
mapping = resolve_sensor_map(sensors)

window = RANGE_OPTIONS[range_label]
latest_ts = df["timestamp"].max()


def S(key):
    return clip_range(get_series(df, mapping, key), latest_ts, window)


def U(key):
    return unit_for(key, sensors, mapping)


# ── Atmospheric conditions ──
st.subheader("Atmospheric Conditions")
cols = st.columns(4)
for col, (key, fmt) in zip(cols, [("pressure", "{:.4f}"), ("air_temp", "{:.2f}"),
                                  ("dew_point", "{:.2f}"), ("rh", "{:.2f}")]):
    val, ts = latest_value(get_series(df, mapping, key))
    label = MEASUREMENTS[key][0]
    with col:
        if val is None:
            st.metric(label, "—")
        else:
            st.metric(f"{label}", f"{fmt.format(val)} {U(key)}")
            st.caption(f"{ts:%b %d, %H:%M %Z}")

# ── Rain + windrose ──
c1, c2, c3 = st.columns(3)
rain = S("rain")
rain_acc = S("rain_acc")
if rain_acc.empty and not rain.empty:
    rain_acc = rain.cumsum()  # fallback when no accumulated sensor exists

with c1:
    st.markdown("**Rainfall Totals**")
    if rain.empty:
        st.info("No rain sensor found.")
    else:
        fig = go.Figure(go.Bar(x=rain.index, y=rain.values, marker_color="#2b8cbe", name="Rain"))
        fig.update_layout(**base_layout("", f"Rain ({U('rain')})"))
        fig.update_yaxes(rangemode="nonnegative")
        st.plotly_chart(fig, width="stretch")

with c2:
    st.markdown("**Accumulated Rainfall**")
    if rain_acc.empty:
        st.info("No accumulated rain data.")
    else:
        st.plotly_chart(line_fig(rain_acc, "Accumulated Rain", f"Accumulated Rain ({U('rain_acc')})",
                                 color="#08519c", title="", nonnegative=True), width="stretch")

with c3:
    st.plotly_chart(
        windrose_fig(S("wind_speed"), S("wind_dir"), U("wind_speed")),
        width="stretch",
    )

# ── Water temp, water depth, latest conditions ──
w1, w2, w3 = st.columns([1, 2, 1.6])

with w1:
    st.markdown("**Water Temperature**")
    val, ts = latest_value(get_series(df, mapping, "water_temp"))
    if val is None:
        st.info("No water temperature sensor found.")
    else:
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=val,
            number=dict(suffix=f" {U('water_temp')}"),
            gauge=dict(axis=dict(range=[0, 100]), bar=dict(color="#5b5bd6")),
        ))
        g.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=10))
        st.plotly_chart(g, width="stretch")
        st.caption(f"{ts:%B %d, %Y %H:%M %Z}")

with w2:
    st.markdown("**Water Depth**")
    depth = S("water_depth")
    if depth.empty:
        st.info("No water depth sensor found.")
    else:
        st.plotly_chart(
            line_fig(depth, "Water Depth", f"Water Depth ({U('water_depth')})",
                     color="#005138", title=""),
            width="stretch",
        )

with w3:
    st.markdown("**Latest Conditions**")
    rows = []
    for key, sn in mapping.items():
        s = get_series(df, mapping, key)
        val, ts = latest_value(s)
        if val is None:
            continue
        rows.append({
            "Measurement": MEASUREMENTS[key][0],
            "Latest Reading": f"{val:.3f} {U(key)}",
            "Time": f"{ts:%b %d, %Y %H:%M %Z}",
        })
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=300)

# ── Sensor location & photos ──
st.subheader("Sensor Location & Photos")


def _photo_sort_key(path: Path):
    nums = re.findall(r"\d+", path.stem)
    return (int(nums[0]) if nums else 10**9, path.name.lower())


@st.cache_data(show_spinner=False)
def load_photo(path_str: str, mtime: float):
    """Return (thumbnail, full_image, None) or (None, None, reason it couldn't be read).

    The thumbnail is center-cropped to THUMB_SIZE so every photo looks the same;
    the full image keeps its original proportions for the full screen view.
    """
    path = Path(path_str)
    try:
        with Image.open(path) as im:
            full = ImageOps.exif_transpose(im).convert("RGB")
            full.thumbnail((1600, 1600))  # keeps the page fast
            thumb = ImageOps.fit(full, THUMB_SIZE, method=Image.LANCZOS, centering=(0.5, 0.5))
            return thumb, full, None
    except Exception:
        head = path.read_bytes()[:64]
        if not head:
            reason = "the file is empty"
        elif head.startswith(b"version https://git-lfs"):
            reason = "it's a Git LFS pointer, not the real image"
        elif head[4:8] == b"ftyp":
            reason = "it looks like an iPhone HEIC photo renamed to .jpg"
        else:
            reason = "it isn't a valid image file"
        return None, None, reason


@st.dialog("Site Photo", width="large")
def show_full_photo(name: str, full):
    st.image(full, caption=name, width="stretch")


photos = sorted(
    (p for p in PHOTOS_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
    key=_photo_sort_key,
) if PHOTOS_DIR.is_dir() else []

map_col, photo_col = st.columns([1, 3])
with map_col:
    st.map(
        pd.DataFrame({"lat": [SENSOR_LAT], "lon": [SENSOR_LON]}),
        latitude="lat", longitude="lon", zoom=15, size=15, color="#005138", height=220,
    )
    st.caption(f"{SENSOR_LAT:.5f}, {SENSOR_LON:.5f}")

with photo_col:
    if not photos:
        st.info("No photos found. Add images (Pic1.jpg, Pic2.jpg, …) to the Photos folder next to this file.")
    else:
        # One row: every photo gets an equal-width column
        for col, photo in zip(st.columns(len(photos), gap="small"), photos):
            with col:
                thumb, full, reason = load_photo(str(photo), photo.stat().st_mtime)
                if thumb is None:
                    st.warning(f"Couldn't read {photo.name}: {reason}.")
                else:
                    st.image(thumb, width="stretch")
                    if st.button("⛶ Full screen", key=f"fs_{photo.name}", width="stretch"):
                        show_full_photo(photo.name, full)

# ── Download ──
st.subheader("Download Data")
wide = df[df["timestamp"] >= latest_ts - window].copy()
name_map = {sn: MEASUREMENTS[k][0] for k, sn in mapping.items()}
wide["measurement"] = wide["sensor_sn"].map(name_map).fillna(wide["sensor_sn"])
wide = wide.pivot_table(index="timestamp", columns="measurement", values="value", aggfunc="first").reset_index()
if "Water Depth" in wide.columns and WATER_DEPTH_OFFSET_IN:
    wide["Water Depth"] = wide["Water Depth"] + WATER_DEPTH_OFFSET_IN / 12.0
wide["timestamp"] = wide["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S %Z")
st.download_button(
    f"Download CSV ({range_label})",
    data=wide.to_csv(index=False).encode("utf-8"),
    file_name=f"potomac_science_center_{range_label.lower().replace(' ', '_')}.csv",
    mime="text/csv",
)
