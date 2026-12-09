"""
Download the raw data used by main_changes.py.

    python download_data.py            # everything
    python download_data.py stations   # PM2.5 / PM10 from Delhi's monitoring stations
    python download_data.py weather    # hourly weather
    python download_data.py fires      # crop-fire detections (needs a free NASA key, ~25 min)
    python download_data.py cams       # CAMS PM2.5 / PM10 history and forecast (seconds)
    python download_data.py live       # top up to this hour + 3-day weather and CAMS forecasts (~3 min)

Sources
- Stations: CPCB / DPCC / IMD / IITM monitoring stations, from the OpenAQ
  public archive (openaq-data-archive on AWS, no key needed). OpenAQ has
  no Delhi data between Nov 2022 and Feb 2025, and holes before that. The
  gaps are filled from the CPCB data repository (airquality.cpcb.gov.in,
  which needs a captcha), through two public GitHub copies of it:
  Vonter/india-cpcb-aqi for 2022 (ODbL) and Riyan-Aggarwal/delhi_pollution_level
  for 2023-2025. Where sources share an hour, OpenAQ is kept.
- Weather: ERA5 reanalysis via the Open-Meteo archive API (CC BY 4.0).
- Pollution forecast: CAMS global atmospheric composition forecasts
  (Copernicus / ECMWF) of PM2.5 and PM10 for Delhi, via the Open-Meteo
  air-quality API (no key). Available from August 2022; past hours are the
  forecasts' first hours, the coming 4 days a real forecast.
- Live use (`live`): the archives above run a few days behind, so this adds
  the latest station hours from the OpenAQ API (free key from
  https://explore.openaq.org/register, then  export OPENAQ_API_KEY=your_key),
  the last 10 days of NASA FIRMS fires, and the Open-Meteo weather forecast
  for the next 4 days (no key).
- Fires: NASA FIRMS, MODIS (Terra + Aqua) active fires over Punjab, Haryana
  and Delhi. Get a free MAP_KEY at https://firms.modaps.eosdis.nasa.gov/api/map_key/
  and set it first:  export FIRMS_MAP_KEY=your_key

All timestamps are UTC (Delhi time = UTC + 5:30).
"""

import concurrent.futures as cf
import datetime as dt
import gzip
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

START_YEAR = 2016
STATIONS_FILE = "delhi_stations.csv"
STATION_HOURLY_FILE = "delhi_stations_hourly.csv.gz"
WEATHER_FILE = "delhi_weather.csv"
FIRES_FILE = "delhi_fires.csv"
WEATHER_FORECAST_FILE = "delhi_weather_forecast.csv"
CAMS_FILE = "delhi_cams.csv"
CAMS_START = dt.date(2022, 8, 1)
OPENAQ_API = "https://api.openaq.org/v3"

# site -> (name, OpenAQ location ids). Some sites were listed under a second
# id for a few years; their readings are merged into one site.
SITES = {
    "rk_puram": ("R K Puram", [17, 7044]),
    "punjabi_bagh": ("Punjabi Bagh", [50, 6357]),
    "anand_vihar": ("Anand Vihar", [235, 5509, 10487]),
    "ito": ("ITO", [5613, 10489]),
    "pusa_imd": ("Pusa (IMD)", [5404]),
    "burari": ("Burari Crossing", [5541]),
    "aya_nagar": ("Aya Nagar", [5570]),
    "north_campus": ("North Campus, DU", [5610]),
    "nsit_dwarka": ("NSIT Dwarka", [5622]),
    "dtu": ("DTU", [5626]),
    "crri_mathura_rd": ("CRRI Mathura Road", [5627]),
    "shadipur": ("Shadipur", [5630]),
    "lodhi_rd_imd": ("Lodhi Road (IMD)", [5634]),
    "lodhi_rd_iitm": ("Lodhi Road (IITM)", [11607]),
    "chandni_chowk": ("Chandni Chowk", [11603]),
    "mandir_marg": ("Mandir Marg", [6358]),
    "dhyan_chand_stadium": ("Major Dhyan Chand National Stadium", [6929]),
    "dwarka_sec8": ("Dwarka Sector 8", [6931]),
    "karni_singh_range": ("Dr. Karni Singh Shooting Range", [6934]),
    "jln_stadium": ("Jawaharlal Nehru Stadium", [6957]),
    "patparganj": ("Patparganj", [6960]),
    "jahangirpuri": ("Jahangirpuri", [8235]),
    "okhla": ("Okhla Phase-2", [8239]),
    "nehru_nagar": ("Nehru Nagar", [8365]),
    "bawana": ("Bawana", [8472]),
    "sonia_vihar": ("Sonia Vihar", [8475]),
    "rohini": ("Rohini", [10831]),
    "ihbas": ("IHBAS, Dilshad Garden", [6359]),
    "alipur": ("Alipur", [6932]),
    "vivek_vihar": ("Vivek Vihar", [6938]),
    "wazirpur": ("Wazirpur", [8915]),
    "ashok_vihar": ("Ashok Vihar", [8917]),
    "aurobindo_marg": ("Sri Aurobindo Marg", [10484]),
    "mundka": ("Mundka", [10486]),
    "narela": ("Narela", [10485]),
    "najafgarh": ("Najafgarh", [10488]),
    "pusa_dpcc": ("Pusa (DPCC)", [6356]),
}

# CPCB repository files, 2023-2025 (file name part -> site). Pinned to the
# commit that was checked against OpenAQ: on hours both have, the two agree
# to within a few µg/m³ once CPCB's timestamps are moved 5 hours back.
CPCB_REPO = ("https://raw.githubusercontent.com/Riyan-Aggarwal/delhi_pollution_level/"
             "6418f7034993febc6e6d8765c2de4a992a9bf851/raw/cpcb")
CPCB_YEARS = (2023, 2024, 2025)
CPCB_SHIFT = pd.Timedelta(hours=-5)  # CPCB time (Delhi) -> this file's UTC hour labels
CPCB_FILES = {
    "site124_rk_puram": "rk_puram",
    "site125_punjabi_bagh": "punjabi_bagh",
    "site301_anand_vihar": "anand_vihar",
    "site117_ito": "ito",
    "site1422_dwarka_sec8": "dwarka_sec8",
    "site1423_jahangirpuri": "jahangirpuri",
    "site1428_okhla_ph2": "okhla",
    "site1426_narela": "narela",
    "site1427_najafgarh": "najafgarh",
    "site1563_pusa_dpcc": "pusa_dpcc",
    # CPCB sites 107 and 109 are the IMD monitors at Pusa and Lodhi Road (the
    # repo's file names say "iitm"); on hours OpenAQ also has, they match it
    "site107_pusa_iitm": "pusa_imd",
    "site109_lodhi_road_imd": "lodhi_rd_imd",
}

# CPCB data repository, 2022: 15-minute readings of every station in India,
# from the public GitHub archive Vonter/india-cpcb-aqi (ODbL licence). It
# fills Nov-Dec 2022, which neither OpenAQ nor the 2023-2025 files have, and
# OpenAQ's holes earlier in 2022. Only the Delhi part of the Parquet file is
# downloaded (~10 MB of 490 MB). Its "UTC" timestamps are really Delhi time:
# moved back 5:30, its hourly averages equal OpenAQ's on the same hours.
CPCB_ARCHIVE_URL = ("https://github.com/Vonter/india-cpcb-aqi/releases/download/"
                    "2022/cpcb-air-quality-2022.parquet")
CPCB_ARCHIVE_SHIFT = pd.Timedelta(hours=-5, minutes=-30)
CPCB_ARCHIVE_SITES = {  # CPCB station id -> site
    "site_124": "rk_puram", "site_125": "punjabi_bagh", "site_301": "anand_vihar",
    "site_117": "ito", "site_107": "pusa_imd", "site_104": "burari",
    "site_108": "aya_nagar", "site_105": "north_campus", "site_115": "nsit_dwarka",
    "site_118": "dtu", "site_103": "crri_mathura_rd", "site_113": "shadipur",
    "site_109": "lodhi_rd_imd", "site_5395": "lodhi_rd_iitm", "site_5393": "chandni_chowk",
    "site_122": "mandir_marg", "site_1425": "dhyan_chand_stadium", "site_1422": "dwarka_sec8",
    "site_1421": "karni_singh_range", "site_1424": "jln_stadium", "site_1431": "patparganj",
    "site_1423": "jahangirpuri", "site_1428": "okhla", "site_1429": "nehru_nagar",
    "site_1560": "bawana", "site_1432": "sonia_vihar", "site_1430": "rohini",
    "site_114": "ihbas", "site_5024": "alipur", "site_1435": "vivek_vihar",
    "site_1434": "wazirpur", "site_1420": "ashok_vihar", "site_1562": "aurobindo_marg",
    "site_1561": "mundka", "site_1426": "narela", "site_1427": "najafgarh",
    "site_1563": "pusa_dpcc",
}

ARCHIVE = "https://openaq-data-archive.s3.amazonaws.com"
DELHI = dict(latitude=28.61, longitude=77.21)
FIRE_BOX = "73.5,27.5,78,32.5"  # west,south,east,north: Punjab, Haryana, Delhi


def get(url, tries=5, headers=None):
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 429 and attempt < tries - 1:  # rate limit: wait it out
                time.sleep(int(error.headers.get("x-ratelimit-reset") or 30) + 1)
                continue
            if error.code < 500 or attempt == tries - 1:
                raise  # 4xx: retrying the same request won't help
            time.sleep(3 * (attempt + 1))
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))


# ------------------------------------------------------------
# Stations (OpenAQ archive)
# ------------------------------------------------------------
def archive_files(location_id):
    files = []
    for year in range(START_YEAR, dt.date.today().year + 1):
        token = None
        while True:
            url = f"{ARCHIVE}/?list-type=2&prefix=records/csv.gz/locationid={location_id}/year={year}/"
            if token:
                url += "&continuation-token=" + urllib.parse.quote(token)
            listing = get(url).decode()
            files += re.findall(r"<Key>(.*?)</Key>", listing)
            token = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", listing)
            if not token:
                break
            token = token.group(1)
    return files


def read_day(key):
    day = pd.read_csv(io.BytesIO(gzip.decompress(get(f"{ARCHIVE}/{key}"))))
    return day[day["parameter"].isin(["pm25", "pm10"])]


def read_cpcb():
    """CPCB repository hourly PM2.5 / PM10, 2023-2025, same layout as OpenAQ's."""
    columns = {}
    for stem, site in CPCB_FILES.items():
        parts = [pd.read_csv(io.BytesIO(get(f"{CPCB_REPO}/cpcb_{stem}_{year}.csv")))
                 for year in CPCB_YEARS]
        cpcb = pd.concat(parts)
        cpcb.index = pd.to_datetime(cpcb["Timestamp"]) + CPCB_SHIFT
        for source, column in (("PM2.5 (µg/m³)", "pm2_5"), ("PM10 (µg/m³)", "pm10")):
            columns[f"{site}_{column}"] = pd.to_numeric(cpcb[source], errors="coerce").round(1)
        print(f"  CPCB {SITES[site][0]}: {cpcb.index.min():%Y-%m} to {cpcb.index.max():%Y-%m}")
    return pd.DataFrame(columns)


class RemoteFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests, so that pyarrow
    downloads only the parts of a Parquet file it needs."""

    def __init__(self, url):
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=90) as response:
            self.url, self.size = response.url, int(response.headers["Content-Length"])
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        return self.position

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.position + n)
        if end <= self.position:
            return b""
        for attempt in range(5):
            try:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{end - 1}"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    data = response.read()
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(3 * (attempt + 1))
        self.position += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def read_cpcb_archive():
    """CPCB 2022 15-minute PM2.5 / PM10 of Delhi -> hourly, same layout as OpenAQ's."""
    import pyarrow.parquet as pq

    table = pq.read_table(RemoteFile(CPCB_ARCHIVE_URL),
                          columns=["Station ID", "Timestamp", "PM2.5 (µg/m³)", "PM10 (µg/m³)"],
                          filters=[("State", "=", "Delhi")]).to_pandas()
    table = table[table["Station ID"].isin(CPCB_ARCHIVE_SITES)]
    time_utc = table["Timestamp"].dt.tz_localize(None) + CPCB_ARCHIVE_SHIFT
    table["date"] = time_utc.dt.ceil("h")  # labelled by the hour they end, as for OpenAQ
    hourly = table.groupby(["Station ID", "date"]).mean(numeric_only=True)
    columns = {}
    for station, site in CPCB_ARCHIVE_SITES.items():
        if station not in hourly.index.get_level_values(0):
            continue
        rows = hourly.loc[station]
        for source, column in (("PM2.5 (µg/m³)", "pm2_5"), ("PM10 (µg/m³)", "pm10")):
            columns[f"{site}_{column}"] = rows[source].round(1)
    print(f"  CPCB 2022 archive: {len(columns) // 2} sites")
    return pd.DataFrame(columns)


def download_stations():
    columns, rows = {}, []
    for site, (name, ids) in SITES.items():
        readings = []
        for location_id in ids:
            files = archive_files(location_id)
            with cf.ThreadPoolExecutor(16) as pool:
                readings += [d for d in pool.map(read_day, files) if len(d)]
        row = {"site": site, "name": name, "openaq_ids": " ".join(map(str, ids)),
               "cpcb_2022": site in CPCB_ARCHIVE_SITES.values(),
               "cpcb_2023_2025": site in CPCB_FILES.values()}
        rows.append(row)
        if not readings:
            continue
        readings = pd.concat(readings)
        row["latitude"] = round(readings["lat"].iloc[0], 5)
        row["longitude"] = round(readings["lon"].iloc[0], 5)
        # 15-minute readings -> hourly averages, labelled by the hour they end (UTC)
        time_utc = pd.to_datetime(readings["datetime"], utc=True).dt.tz_convert(None)
        readings["date"] = time_utc.dt.ceil("h")
        hourly = readings.pivot_table(index="date", columns="parameter", values="value", aggfunc="mean")
        for parameter, column in (("pm25", "pm2_5"), ("pm10", "pm10")):
            if parameter in hourly:
                columns[f"{site}_{column}"] = hourly[parameter].round(1)
        print(f"  {name}: {len(hourly)} hours, {hourly.index.min():%Y-%m} to {hourly.index.max():%Y-%m}")

    table = pd.DataFrame(columns)
    # fill OpenAQ's gaps from the CPCB files; where both have an hour, keep OpenAQ
    table = table.combine_first(read_cpcb_archive()).combine_first(read_cpcb()).sort_index()
    table.index.name = "date"
    table.to_csv(STATION_HOURLY_FILE, compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(rows).to_csv(STATIONS_FILE, index=False)
    print(f"Saved → {STATION_HOURLY_FILE}, {STATIONS_FILE}")


# ------------------------------------------------------------
# Weather (ERA5 via Open-Meteo)
# ------------------------------------------------------------
def download_weather():
    variables = WEATHER_VARIABLES
    last_day = dt.date.today() - dt.timedelta(days=6)  # ERA5 runs ~5 days behind
    parts = []
    for year in range(START_YEAR, last_day.year + 1):
        end = min(dt.date(year, 12, 31), last_day)
        url = ("https://archive-api.open-meteo.com/v1/archive?"
               + urllib.parse.urlencode({**DELHI, "start_date": f"{year}-01-01", "end_date": end,
                                         "hourly": variables, "timezone": "GMT"}))
        parts.append(pd.DataFrame(json.loads(get(url))["hourly"]))
        time.sleep(1)
    weather = weather_table(pd.concat(parts))
    weather.to_csv(WEATHER_FILE, index=False)
    print(f"Saved → {WEATHER_FILE} ({len(weather)} hours)")


WEATHER_VARIABLES = ("temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,"
                     "precipitation,surface_pressure,cloud_cover,shortwave_radiation,boundary_layer_height")


def weather_table(w):
    """Open-Meteo hourly response -> this project's weather columns."""
    return pd.DataFrame({
        "date": pd.to_datetime(w["time"]),
        "temperature_c": w["temperature_2m"],
        "humidity_pct": w["relative_humidity_2m"],
        "wind_speed_ms": (w["wind_speed_10m"] / 3.6).round(2),  # km/h -> m/s
        "wind_dir_deg": w["wind_direction_10m"],
        "precip_mm": w["precipitation"],
        "pressure_hpa": w["surface_pressure"],
        "cloud_cover_pct": w["cloud_cover"],
        "solar_wm2": w["shortwave_radiation"],
        "boundary_layer_m": w["boundary_layer_height"],
    }).dropna(subset=["temperature_c"])


# ------------------------------------------------------------
# Crop fires (NASA FIRMS, MODIS)
# ------------------------------------------------------------
def download_fires():
    key = firms_key()
    if not key:
        return
    api = "https://firms.modaps.eosdis.nasa.gov/api"
    status = get(f"https://firms.modaps.eosdis.nasa.gov/mapserver/mapkey_status/?MAP_KEY={key}").decode()
    if "transaction_limit" not in status:
        print(f"Skipping fires: NASA did not accept FIRMS_MAP_KEY ({status[:80]})")
        return
    availability = get(f"{api}/data_availability/csv/{key}/MODIS_SP").decode().splitlines()
    archive_end = availability[1].split(",")[2]  # last day in the quality-checked archive

    def five_days(day):
        source = "MODIS_SP" if str(day) <= archive_end else "MODIS_NRT"
        url = f"{api}/area/csv/{key}/{source}/{FIRE_BOX}/5/{day}"
        for attempt in range(30):
            try:
                text = get(url).decode()
            except urllib.error.HTTPError as error:  # FIRMS answers 400 when over its limit
                text = error.read().decode(errors="replace")
            if text.startswith("latitude"):
                return pd.read_csv(io.StringIO(text))
            # Over the 10-minute request limit, or a passing server hiccup
            # (FIRMS sometimes answers "Invalid MAP_KEY" for a good key): wait, retry.
            time.sleep(60)
        raise RuntimeError(f"FIRMS: no data for {day}: {text[:80]}")

    day, days = dt.date(START_YEAR, 1, 1), []
    while day <= dt.date.today():
        days.append(day)
        day += dt.timedelta(days=5)
    # NASA allows 5,000 "transactions" per 10 minutes and a 5-day request
    # over this area uses several, so this takes a while (about 20-30 min).
    with cf.ThreadPoolExecutor(2) as pool:
        fires = pd.concat(pool.map(five_days, days))
    hourly = fire_hours(fires)
    hourly.to_csv(FIRES_FILE)
    print(f"Saved → {FIRES_FILE} ({int(hourly['fire_count'].sum())} fire detections)")


def firms_key():
    key = os.environ.get("FIRMS_MAP_KEY")
    if not key:
        print("Skipping fires: set FIRMS_MAP_KEY first (free key from NASA FIRMS).")
    return key


def fire_hours(fires):
    """FIRMS detections -> hourly count and total fire radiative power."""
    fires = fires.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time", "satellite"])
    # keep vegetation fires ("type" is only in the archive) with confidence >= 30%
    if "type" in fires:
        fires = fires[fires["type"].fillna(0) == 0]
    fires = fires[pd.to_numeric(fires["confidence"], errors="coerce") >= 30].copy()
    fires["date"] = pd.to_datetime(fires["acq_date"]) + pd.to_timedelta(fires["acq_time"] // 100, unit="h")
    return fires.groupby("date").agg(fire_count=("frp", "size"), fire_frp_mw=("frp", "sum")).round(1)


# ------------------------------------------------------------
# Live use: top the archives up to the current hour
# ------------------------------------------------------------
def download_weather_forecast():
    """Open-Meteo forecast: the last 14 days and the next 4 (same variables
    and units as the ERA5 history; on past hours the two agree)."""
    url = ("https://api.open-meteo.com/v1/forecast?"
           + urllib.parse.urlencode({**DELHI, "hourly": WEATHER_VARIABLES, "timezone": "GMT",
                                     "past_days": 14, "forecast_days": 4}))
    weather = weather_table(pd.DataFrame(json.loads(get(url))["hourly"]))
    weather.to_csv(WEATHER_FORECAST_FILE, index=False)
    print(f"Saved → {WEATHER_FORECAST_FILE} ({weather['date'].min():%Y-%m-%d} to "
          f"{weather['date'].max():%Y-%m-%d %H:%M} UTC)")


def update_stations_recent():
    """Add the hours since the OpenAQ archive's last day from the OpenAQ API.
    Raw 15-minute readings are averaged into hours exactly as in
    download_stations, so the values match the archive's (checked: identical
    on the hours both have). The API's values replace the last two days, so
    an hour that was still filling up last time gets completed."""
    key = os.environ.get("OPENAQ_API_KEY")
    if not key:
        print("Skipping recent station hours: set OPENAQ_API_KEY first (free key from OpenAQ).")
        return
    headers = {"X-API-Key": key}
    api = lambda path: json.loads(get(f"{OPENAQ_API}/{path}", headers=headers))
    table = pd.read_csv(STATION_HOURLY_FILE, parse_dates=["date"]).set_index("date")
    start = table.dropna(how="all").index.max() - pd.Timedelta(days=2)
    start_text = f"{start:%Y-%m-%dT%H:%M:%SZ}"
    columns = {}
    for site, (name, ids) in SITES.items():
        readings = {}
        for location_id in ids:
            for sensor in api(f"locations/{location_id}/sensors")["results"]:
                parameter = sensor["parameter"]["name"]
                last = (sensor.get("datetimeLast") or {}).get("utc")
                if parameter not in ("pm25", "pm10") or not last or last < start_text:
                    continue
                page = 1
                while True:
                    answer = api(f"sensors/{sensor['id']}/measurements?datetime_from={start_text}"
                                 f"&limit=1000&page={page}")
                    for m in answer["results"]:
                        readings.setdefault(parameter, []).append(
                            (m["period"]["datetimeTo"]["utc"], m["value"]))
                    if len(answer["results"]) < 1000:
                        break
                    page += 1
        for parameter, column in (("pm25", "pm2_5"), ("pm10", "pm10")):
            if parameter in readings:
                r = pd.DataFrame(readings[parameter], columns=["time", "value"])
                r = r[r["value"] >= 0]  # OpenAQ marks missing readings with negative values
                time_utc = pd.to_datetime(r["time"], utc=True).dt.tz_convert(None)
                columns[f"{site}_{column}"] = r.groupby(time_utc.dt.ceil("h"))["value"].mean().round(1)
    recent = pd.DataFrame(columns)
    added = recent.index.difference(table.index)
    table = recent.combine_first(table).sort_index()
    table.index.name = "date"
    table.to_csv(STATION_HOURLY_FILE, compression={"method": "gzip", "mtime": 0})
    print(f"Saved → {STATION_HOURLY_FILE} (+{len(added)} new hours, up to {table.index.max():%Y-%m-%d %H:%M} UTC)")


def update_fires_recent():
    """Replace the last 10 days of the fire file with FIRMS near-real-time data."""
    key = firms_key()
    if not key:
        return
    api = "https://firms.modaps.eosdis.nasa.gov/api"
    today = dt.date.today()
    parts = []
    for first_day in (today - dt.timedelta(days=9), today - dt.timedelta(days=4)):
        text = get(f"{api}/area/csv/{key}/MODIS_NRT/{FIRE_BOX}/5/{first_day}").decode()
        if not text.startswith("latitude"):
            print(f"Skipping fires: FIRMS answered {text[:80]}")
            return
        parts.append(pd.read_csv(io.StringIO(text)))
    recent = fire_hours(pd.concat(parts))
    fires = pd.read_csv(FIRES_FILE, parse_dates=["date"]).set_index("date")
    since = pd.Timestamp(today - dt.timedelta(days=9))
    fires = pd.concat([fires[fires.index < since], recent]).sort_index()
    fires.to_csv(FIRES_FILE)
    print(f"Saved → {FIRES_FILE} (last 10 days from FIRMS near-real-time)")


def download_cams():
    """CAMS PM2.5, PM10 and dust over Delhi (µg/m³), August 2022 to 4 days ahead."""
    parts, start = [], CAMS_START
    last_day = dt.date.today() + dt.timedelta(days=4)
    while start <= last_day:
        end = min(dt.date(start.year, 12, 31), last_day)
        url = ("https://air-quality-api.open-meteo.com/v1/air-quality?"
               + urllib.parse.urlencode({**DELHI, "hourly": "pm2_5,pm10,dust", "timezone": "GMT",
                                         "start_date": start, "end_date": end}))
        parts.append(pd.DataFrame(json.loads(get(url))["hourly"]))
        start = end + dt.timedelta(days=1)
        time.sleep(1)
    cams = pd.concat(parts).rename(columns={"time": "date"})
    cams["date"] = pd.to_datetime(cams["date"])
    cams = cams.dropna(subset=["pm2_5"])
    cams.to_csv(CAMS_FILE, index=False)
    print(f"Saved → {CAMS_FILE} ({cams['date'].min():%Y-%m-%d} to {cams['date'].max():%Y-%m-%d %H:%M} UTC)")


def download_live():
    update_stations_recent()
    update_fires_recent()
    download_weather_forecast()
    download_cams()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("stations", "all"):
        download_stations()
    if what in ("weather", "all"):
        download_weather()
    if what in ("fires", "all"):
        download_fires()
    if what in ("cams", "all"):
        download_cams()
    if what == "live":
        download_live()
