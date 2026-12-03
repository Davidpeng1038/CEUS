"""Step 0 - data preparation (Sections 3.6, S2, S11).

Taiwan: actual-price registration, 17 station areas.
    filters : 2012-08 <= date <= 2026-05; unit price >= NT$10,000/m2;
              great-circle distance to the *corrected* hub (Table S2a) <= 10 km;
              land area > 0 and main-building area > 0.   ->  N = 221,718
    fixes   : 4 wrong hub coordinates (Tainan, Miaoli, Songzhu, Chiayi) are replaced
              and distances recomputed; Taipei transactions mislabelled
              "Nangang District" are set to "Zhongzheng District" (S11).
    joins   : commercial density (TR_shops_density_1030.csv) as station constants.
California: 1990 block groups (Géron, 2019) matched to county polygons;
    top-coded values (>= 500,000) and missing bedrooms removed; counties with
    >= 120 block groups are the held-out units.               ->  19,448 / 29 counties
The MRT / THSR / TRA ridership files are summarised as station descriptors only
(the paper's feature set F0 does not use ridership).
"""
import geopandas as gpd
import numpy as np
import pandas as pd

from common import CACHE, DATA, HUBS, TAB, save_table


def haversine(lat1, lon1, lat2, lon2):
    r, p = 6371.0088, np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * r * np.arcsin(np.sqrt(a))


def first_int(s):
    s = str(s).split(",")[0].strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


# ------------------------------------------------------------------ Taiwan
raw = pd.read_csv(DATA / "houseing_price_cleaned_eng_1120.csv", encoding="utf-8-sig",
                  low_memory=False)
raw["area"] = raw["Station Name"].str.strip().str.replace(" Station", "", regex=False)
tw = raw[raw["area"].isin(HUBS["area"])].copy()
tw = tw.merge(HUBS[["area", "lat", "lon"]], on="area", how="left")
tw["date"] = pd.to_datetime(tw["Transaction Date"], errors="coerce")
tw["dist"] = haversine(tw["lat"], tw["lon"], tw["Latitude2"], tw["Longitude2"])

keep = ((tw["date"] >= "2012-08-01") & (tw["date"] < "2026-06-01")
        & (tw["Unit Price"] >= 10_000) & (tw["dist"] <= 10)
        & (tw["Total Land Area"] > 0) & (tw["Main Building Area"] > 0))
tw = tw[keep].copy()

# district fix (S11)
bad = (tw["area"] == "Taipei") & (tw["District"] == "Nangang District")
tw.loc[bad, "District"] = "Zhongzheng District"

dens = pd.read_csv(DATA / "TR_shops_density_1030.csv")
dens["area"] = dens["Station Name"].str.strip().str.replace(" Station", "", regex=False)
dens = dens.rename(columns={"Density 500m (per km2)": "dens500",
                            "Density 1000m (per km2)": "dens1000",
                            "Density 1500m (per km2)": "dens1500"})
tw = tw.merge(dens[["area", "dens500", "dens1000", "dens1500"]], on="area", how="left")

d = tw["date"]
tw["t"] = d.dt.year + (d.dt.dayofyear - 1) / 365.25
out = pd.DataFrame({
    "City": tw["City"], "District": tw["District"], "Station": tw["area"],
    "area": tw["area"], "dens500": tw["dens500"], "dens1000": tw["dens1000"],
    "dens1500": tw["dens1500"], "dist": tw["dist"], "t": tw["t"], "date": tw["date"],
    "land_area": tw["Total Land Area"], "bldg_area": tw["Main Building Area"],
    "floor": tw["Floor"].map(first_int), "bedrooms": tw["Bedrooms"],
    "living": tw["Living Rooms"], "age": tw["Building Age"], "parking": tw["Parking Lot"],
    "price": tw["Unit Price"].astype(float),
    "lat_obj": tw["Latitude2"], "lon_obj": tw["Longitude2"],
})
out["loc_id"] = (out["area"] + "_" + out["lat_obj"].round(6).astype(str) + "_"
                 + out["lon_obj"].round(6).astype(str))
out = out.sort_values(["date", "area"], kind="mergesort").reset_index(drop=True)
split_date = out["date"].iloc[int(np.floor(0.8 * len(out)))]
out["test80"] = np.arange(len(out)) >= int(np.floor(0.8 * len(out)))  # final 20% rows
out.attrs["split_date"] = split_date
out.to_pickle(CACHE / "taiwan_clean.pkl")
print(f"Taiwan N = {len(out):,}; split date (80th pct) = {split_date.date()}; "
      f"test n = {out['test80'].sum():,}; post-split n = {(out['date'] >= split_date).sum():,}")

desc = (out.groupby("area")["price"].agg(n="size", mean="mean", median="median", sd="std")
        .reset_index().merge(HUBS, on="area"))
save_table(desc.round(2), "S2b_station_area_prices_check")

# ------------------------------------------------------------------ California
ca = pd.read_csv(DATA / "California_Housing_Dataset.csv")
cty = gpd.read_file(DATA / "ca_counties.geojson")[["name", "geometry"]].to_crs(3310)
pts = gpd.GeoDataFrame(ca, geometry=gpd.points_from_xy(ca.longitude, ca.latitude),
                       crs=4326).to_crs(3310)
j = gpd.sjoin_nearest(pts, cty, how="left")  # 'within' where inside, nearest otherwise
j = j[~j.index.duplicated()]
ca["county"] = j["name"].values
ca = ca[(ca["median_house_value"] < 500_000) & ca["total_bedrooms"].notna()].copy()
ca["rooms_per_hh"] = ca["total_rooms"] / ca["households"]
ca["bedrooms_per_room"] = ca["total_bedrooms"] / ca["total_rooms"]
ca["pop_per_hh"] = ca["population"] / ca["households"]
vc = ca["county"].value_counts()
ca["heldout"] = ca["county"].map(vc >= 120)
ca = ca.reset_index(drop=True)
ca.to_pickle(CACHE / "california_clean.pkl")
print(f"California N = {len(ca):,}; held-out counties = {(vc >= 120).sum()}")

# ------------------------------------------------------------------ ridership (descriptive)
rows = []
for f, sysname, col in [("MRT_eng_1029.csv", "MRT", "MRT Station Name"),
                        ("THSR_eng_1107.csv", "THSR", "THSR Station Name"),
                        ("TR_eng_1028.csv", "TRA", "TRA Station Name")]:
    r = pd.read_csv(DATA / f, encoding="utf-8-sig", dtype=str)
    r["vol"] = pd.to_numeric(r["Passenger Volume"].str.replace(r"[,\s]", "", regex=True),
                             errors="coerce")
    r["area"] = r[col].str.strip().str.replace(" Station", "", regex=False)
    r["year"] = r["Year_Month"].str[:4]
    a = r[r["year"] == "2025"].groupby("area")["vol"].sum().rename(f"{sysname}_2025")
    rows.append(a)
rid = pd.concat(rows, axis=1).reset_index().rename(columns={"index": "area"})
rid = HUBS[["area", "hub_type"]].merge(rid, on="area", how="left")
save_table(rid, "S2c_ridership_2025_descriptive",
           "Monthly passenger volumes summed over 2025 (descriptive; not a model feature).")
