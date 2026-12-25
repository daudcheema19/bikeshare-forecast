"""Mobi trip history, used only to build hourly station profiles for the live forecasts.

Vancouver Bike Share publishes monthly trip files at https://www.mobibikes.ca/en/system-data
under a data licence that allows use in non-commercial analyses but not republishing the
data. So the raw files stay under data/ (git-ignored) and nothing derived per station is
committed: only forecasts and aggregate accuracy numbers.

Departure and return times are rounded to the nearest hour. Station names start with the
station's four-digit code, which is its GBFS station_id.

  python -m bikecast.mobi_trips            # download and convert every month listed below
"""

from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

from .flows import BIN

# Google Drive file ids from the system-data page, by the month the file is labelled with.
DRIVE_IDS = {
    "202501": "1HZAJUC7jyvkye6oy6ffWf4nHtqwOQ1aa",
    "202502": "17-exUUZttoogAFQxpzkAHGCBIeUiu2GU",
    "202503": "1fmz6GWsnmIgYqRFa4LzPW5xPUVolq6px",
    "202504": "1N_Hk_kGCupvO15zs85IemwH7wTwR0vaO",
    "202505": "1Cj7NgbCrWJJjuty4E0qtCT8b_fLJJrTy",
    "202506": "1pfOI2AIgS_qiSeHbKqFm_egIGFJGXDxO",
    "202507": "1AZUDC3UNb7nXNDcCTGIJyAlVTdakGqBf",
    "202508": "1wH1hGY4u4PFU2tOA2iVB2YqZB2k6mD07",
    "202509": "1J7C5G5vNSmDkqfoUTsQ_LnQVaR-X737J",
    "202510": "1yohvHSSBqxxaN-cvTFfK-h5OFCBfmzIi",
    "202511": "1up0ysRQylyweDN1SRsaCrZesBs_gaGPc",
    "202512": "1oE3m-KLr_7SyvQopEGCvkMnZ_jlv-9FP",
    "202601": "10jnaOurjlVRfZUQQBby_pNNvhMvRE57Z",
    "202602": "12TDQat06FaacqWvY3oSpLYb8VexQACYC",
    "202603": "1juChYWJMOe6tibuMeIERMHi5KQB-AQR0",
    "202604": "1SgVj92gqvFwPtwY5E-M8QnN_rgiSazsU",
    "202605": "1Jhn1Rr3KQjALu886PcqmMY5WQYkqr9vD",
    "202606": "138WOueWybVMe1eY6IkrJF0R9vroKo2Ak",
    "202607": "18qIV_Zzb0hdf7dr3Zajwx6s8y5Brgpbq",
    "202608": "1RJBjRoAg7piiCbmgkVrkcnh5VSnTbYF-",
    "202609": "1PKDvo2iBkhw6XdyfKbylLP10IJ43K9aA",
    "202610": "1BgQo4k-tG57E1lPEGKI1LoMspRmbp_cu",
    "202611": "1g_GN6FqdtnuMn-muIWBa6UGp19_Er5Pk",
}
URL = "https://drive.google.com/uc?export=download&id={id}"
TZ = "America/Vancouver"
# These two files (the name-only format) give times in UTC; every other month is local time.
# Shifting them 7 hours (PDT) lines their time-of-day curve up with the neighbouring months.
UTC_MONTHS = {"202505", "202506"}


def parse(raw: bytes, utc: bool = False) -> pd.DataFrame:
    """One month's CSV to a tidy frame. Column names and formats vary between months; most
    months prefix station names with their four-digit code, a few (mid-2025) give the name only."""
    df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", low_memory=False)
    out = {
        "departed_at": pd.to_datetime(df["Departure"], errors="coerce", format="mixed"),
        "returned_at": pd.to_datetime(df["Return"], errors="coerce", format="mixed"),
    }
    if utc:
        for c in ("departed_at", "returned_at"):
            out[c] = out[c].dt.tz_localize("UTC").dt.tz_convert(TZ).dt.tz_localize(None)
    for side, col in (("start", "Departure station"), ("end", "Return station")):
        parts = df[col].astype("string").str.strip().str.extract(r"^(?:(\d{4})\s+)?(.*)$")
        out[f"{side}_id"] = parts[0]
        out[f"{side}_name"] = parts[1].replace("", pd.NA)
    electric = next(c for c in ("Electric bike", "Electric") if c in df)
    out["electric"] = df[electric].astype("string").str.lower().eq("true")
    out["duration_s"] = pd.to_numeric(df["Duration (sec.)"], errors="coerce")
    # A few months flag staff (rebalancing, maintenance) trips; the others removed them already.
    out["staff"] = df["Manager"].astype("string").str.lower().eq("true") if "Manager" in df else False
    df = pd.DataFrame(out)
    # Most files round times to the hour; at least one (May 2025) does not.
    df["exact"] = bool((df["departed_at"].dt.minute != 0).mean() > 0.5)
    return df


def fetch_month(yyyymm: str, root: Path = Path("data")) -> Path:
    out = root / "trips" / "mobi" / f"{yyyymm}.parquet"
    if out.exists():
        return out
    raw_path = root / "raw" / "mobi" / f"{yyyymm}.csv"
    if raw_path.exists():
        raw = raw_path.read_bytes()
    else:
        req = urllib.request.Request(URL.format(id=DRIVE_IDS[yyyymm]), headers={"User-Agent": "bikecast/0.1"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read()
        if raw.lstrip()[:1] == b"<":
            raise RuntimeError(f"{yyyymm}: Drive returned a web page, not the CSV")
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(raw)
    df = parse(raw, utc=yyyymm in UTC_MONTHS)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def load(root: Path = Path("data")) -> pd.DataFrame:
    """All downloaded months, de-duplicated (a trip can appear in two monthly files)."""
    files = sorted((root / "trips" / "mobi").glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.drop_duplicates()


def normalize_name(s: pd.Series) -> pd.Series:
    return s.astype("string").str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()


def fill_station_ids(trips: pd.DataFrame, gbfs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Give name-only rows a station code: first from the most common code for that name in
    the coded months, then from today's GBFS names. Returns the trips and match shares."""
    coded = pd.concat(
        [trips[["start_id", "start_name"]].set_axis(["id", "name"], axis=1), trips[["end_id", "end_name"]].set_axis(["id", "name"], axis=1)]
    ).dropna()
    coded["key"] = normalize_name(coded["name"])
    by_name = coded.groupby("key")["id"].agg(lambda x: x.value_counts().index[0])
    gb = pd.Series(gbfs["station_id"].values, index=normalize_name(gbfs["name"]).values)
    gb = gb[~gb.index.duplicated()]
    out = trips.copy()
    info = {}
    for side in ("start", "end"):
        missing = out[f"{side}_id"].isna() & out[f"{side}_name"].notna()
        key = normalize_name(out.loc[missing, f"{side}_name"])
        filled = key.map(by_name).fillna(key.map(gb))
        out.loc[missing, f"{side}_id"] = filled.values
        info[f"{side}_name_only_rows"] = int(missing.sum())
        info[f"{side}_name_only_matched_share"] = round(float(filled.notna().mean()), 4) if missing.any() else None
    return out, info


def clean(trips: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop staff trips and sub-minute re-docks (Divvy's files exclude trips under 60 s too)."""
    bad = trips["staff"] | trips["departed_at"].isna() | ~trips["duration_s"].between(60, 86400)
    return trips[~bad], {"trips": len(trips), "dropped": int(bad.sum())}


def flows(trips: pd.DataFrame, station_ids) -> pd.DataFrame:
    """Departures and arrivals per station per 15-minute bin, as floats: a trip whose time
    was rounded to hour H is spread a quarter each over bins H-30, H-15, H and H+15 min."""
    ids = set(station_ids)
    parts = []
    for side, col, kind in (("start", "departed_at", "dep"), ("end", "returned_at", "arr")):
        df = trips.loc[trips[f"{side}_id"].isin(ids) & trips[col].notna(), [f"{side}_id", col, "electric", "exact"]]
        df.columns = ["station_key", "t", "e", "exact"]
        exact = df[df["exact"]].assign(bin=lambda d: d["t"].dt.floor(BIN), w=1.0)
        rounded = df[~df["exact"]]
        spread = [rounded.assign(bin=rounded["t"] + pd.Timedelta(minutes=m), w=0.25) for m in (-30, -15, 0, 15)]
        both = pd.concat([exact, *spread], ignore_index=True)
        both["we"] = both["w"] * both["e"].astype("float64")
        g = both.groupby(["station_key", "bin"])[["w", "we"]].sum()
        g.columns = [kind, f"{kind}_e"]
        parts.append(g)
    return pd.concat(parts, axis=1).fillna(0).astype("float32").reset_index()


def main() -> int:
    for m in DRIVE_IDS:
        path = fetch_month(m)
        print(m, len(pd.read_parquet(path)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
