#RISS: Ridley Island Shore Station
#VRID: Ridley Island
#KVIP: Kitamaat Village Underwater Network   (CTD: KVIP.C2, oxygen: KVIP.O1)
#KVSS: Kitamaat Village Shore Station
#HBIP: Hartley Bay Underwater Network        (CTD and oxygen both under HBIP)

#FGPPN: Folger Pinnacle
#NCBC: Barkley Upper Slope
#DIIP: Digby Island Underwater Network       (CTD: DIIP.C1, oxygen: DIIP.O1)


"""Build a sites.json entry for one ONC site from ONC's own records.

Standalone: uses the onc client library (pip install onc), plus gsw if available.

    python Get_Site_Info.py NCBC                                # CTD and oxygen under one code
    python Get_Site_Info.py DIIP --ctd DIIP.C1 --oxy DIIP.O1    # instruments under child codes
    python Get_Site_Info.py DIIP --ctd DIIP.C1 --oxy DIIP.O1 --add
                                       # also add/replace it in sites.json (backup: sites.json.bak)

SITE is the code the package uses for the site (file names, baseline rows, sites.json).
--ctd and --oxy are the ONC location codes the CTD and oxygen data are filed under; each
defaults to SITE. When they differ from SITE they are saved as "ctd_code" and "oxy_code",
which monitor.py uses to fetch the live data.

What it fills in, and from where:
  code, name          SITE and its ONC location record
  ctd_code, oxy_code  the --ctd / --oxy codes, when they differ from SITE
  lat, lon, depth_m   the most recent CTD deployment (where the instrument actually is),
                      falling back to the CTD location record
  pressure_dbar       from depth and latitude (gsw.p_from_z)
  instrument_changes  CTD and OXYSENSOR device swaps from the deployment records,
                      merged when within 12 h (same rule as the build script)
  despike floors      a starting guess by depth, NOT from ONC: check the build script's
                      check plot and adjust

It also prints every CTD and oxygen deployment, warns about gaps, overlaps, depth changes
and CTD/oxygen mismatches, and prints the first CTD date (the start date for the build
script's SITES).

--add puts the entry in sites.json, but monitor.py skips the site (with a warning) until
history/<SITE>_hourly_qc.parquet, the baseline rows and pre2026_records_godin exist,
i.e. until the build script has been run for it.
"""
import argparse, json, os, shutil, sys
from datetime import datetime
from pathlib import Path
from onc import ONC




API_TOKEN = ""
HERE = Path(__file__).resolve().parent
CATS = (("CTD", ["salinity", "sigma0"]), ("OXYSENSOR", ["O2"]))
GAP_DAYS = 30


def token():
    t = (API_TOKEN or "").strip() or os.environ.get("ONC_API_TOKEN", "").strip()
    if not t and (Path.home() / ".onc_token").exists():
        t = (Path.home() / ".onc_token").read_text().strip()
    if not t:
        sys.exit("No ONC token: set API_TOKEN in this script, ONC_API_TOKEN, or ~/.onc_token")
    return t


"""
onc = ONC(token())
locations = onc.getLocations()
for location in locations:
    print(
        f"{location.get('locationCode', 'N/A'):15} "
        f"{location.get('locationName', 'N/A')}")
"""


def ask(fn, filters):
    """ONC call that returns [] instead of raising when nothing matches (HTTP 400/404)."""
    try:
        return fn(filters) or []
    except Exception as e:
        msg = str(e)
        if "400" in msg or "404" in msg:
            return []
        raise


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def pressure(depth, lat):
    try:
        import gsw
        return round(float(gsw.p_from_z(-depth, lat)), 1)
    except ImportError:                      # close enough above ~1000 m
        return round(depth * 1.0094, 1)


def despike_guess(depth):
    # same floors the existing sites use for similar depths
    if depth < 100:
        return 0.5, 1.0                      # FGPPN, 25 m
    return 0.04, 0.03                        # NCBC, 396 m, and deeper sites


def location(onc, code):
    loc = ask(onc.getLocations, {"locationCode": code})
    if not loc:
        sys.exit(f"ONC has no location {code}")
    return loc[0]


def check_sequence(cat, loc_code, d):
    """Warn about overlapping deployments (two instruments at once) and long gaps."""
    for prev, nxt in zip(d[:-1], d[1:]):
        pe, nb = ts(prev.get("end")), ts(nxt["begin"])
        if pe is None or pe > nb:
            print(f"  Warning: {cat} deployments at {loc_code} overlap ({prev['deviceCode']} and "
                  f"{nxt['deviceCode']} from {nxt['begin'][:10]}). Device changes there may be wrong.")
        elif (nb - pe).days > GAP_DAYS:
            print(f"  Gap: no {cat} from {prev['end'][:10]} to {nxt['begin'][:10]} ({(nb - pe).days} days)")
    if d and d[-1].get("end"):
        print(f"  Note: the latest {cat} deployment ended {d[-1]['end'][:16]} (no ongoing deployment).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", help="site code used by the package, e.g. DIIP")
    ap.add_argument("--ctd", help="ONC location code of the CTD (default: SITE)")
    ap.add_argument("--oxy", help="ONC location code of the oxygen sensor (default: SITE)")
    ap.add_argument("--add", action="store_true", help="add/replace the entry in sites.json")
    a = ap.parse_args()
    code = a.site.upper()
    codes = {"CTD": (a.ctd or code).upper(), "OXYSENSOR": (a.oxy or code).upper()}
    onc = ONC(token())

    site_loc = location(onc, code)
    print(f"{code}: {site_loc.get('locationName')}  (location record: {site_loc.get('lat')}, "
          f"{site_loc.get('lon')}, {site_loc.get('depth')} m)")
    if site_loc.get("description"):
        print(" ", " ".join(site_loc["description"].split())[:300])
    locs = {cat: (site_loc if c == code else location(onc, c)) for cat, c in codes.items()}
    for cat, c in codes.items():
        if c != code:
            print(f"  {cat} under {c}: {locs[cat].get('locationName')}")

    deps, events = {}, []
    for cat, vars_ in CATS:
        d = sorted(ask(onc.getDeployments, {"locationCode": codes[cat], "deviceCategoryCode": cat}),
                   key=lambda x: x["begin"])
        deps[cat] = d
        print(f"\n{cat} at {codes[cat]}: {len(d)} deployments")
        for x in d:
            print(f"  {x['begin'][:16]} – {(x.get('end') or 'ongoing')[:16]:16}  {x['deviceCode']:22} "
                  f"depth {x.get('depth')}  {x.get('lat')}, {x.get('lon')}")
        check_sequence(cat, codes[cat], d)
        for prev, nxt in zip(d[:-1], d[1:]):
            if prev["deviceCode"] != nxt["deviceCode"]:
                events.append((ts(nxt["begin"]), vars_, f"{prev['deviceCode']} → {nxt['deviceCode']}"))

    if not deps["CTD"]:
        sys.exit(f"\n{codes['CTD']} has no CTD deployments: it can't be used by the monitor. "
                 "Check whether the CTD sits under a child location code (e.g. "
                 f"{code}.C1) and pass it with --ctd.")
    if not deps["OXYSENSOR"]:
        print(f"\nWARNING: no oxygen sensor deployments at {codes['OXYSENSOR']}; O2 will be empty. "
              "If the site has oxygen, find its code (e.g. .O1) and pass it with --oxy.")
    else:
        # the CTD and oxygen sensor should be on the same platform
        c, o = deps["CTD"][-1], deps["OXYSENSOR"][-1]
        if c["begin"][:10] != o["begin"][:10] or (
                c.get("depth") is not None and o.get("depth") is not None and abs(c["depth"] - o["depth"]) > 2):
            print(f"\nWarning: latest CTD ({c['begin'][:10]}, {c.get('depth')} m) and oxygen "
                  f"({o['begin'][:10]}, {o.get('depth')} m) deployments don't match. Check they are on the same platform.")

    # instrument changes, CTD and oxygen merged when within 12 h
    events.sort(key=lambda e: e[0])
    merged = []
    for t, v, dev in events:
        if merged and (t - merged[-1]["_t"]).total_seconds() < 12 * 3600:
            merged[-1]["vars"] = sorted(set(merged[-1]["vars"]) | set(v), key=["O2", "salinity", "sigma0"].index)
            merged[-1]["devices"] += "; " + dev
        else:
            merged.append({"_t": t, "vars": list(v), "devices": dev})
    changes = [{"date": m["_t"].strftime("%Y-%m-%dT%H:%MZ"), "vars": m["vars"], "devices": m["devices"]}
               for m in merged]

    last, cl = deps["CTD"][-1], locs["CTD"]
    lat = last.get("lat") if last.get("lat") is not None else cl.get("lat")
    lon = last.get("lon") if last.get("lon") is not None else cl.get("lon")
    depth = last.get("depth") if last.get("depth") is not None else cl.get("depth")
    if None in (lat, lon, depth):
        sys.exit("Missing lat/lon/depth in both the deployment and location records: fill them in by hand")
    depths = sorted({x.get("depth") for x in deps["CTD"] if x.get("depth") is not None})
    if len(depths) > 1 and max(depths) - min(depths) > max(2, 0.05 * max(depths)):
        print(f"\nWarning: CTD depth changed between deployments ({depths} m). "
              "The history mixes depths; using the latest.")

    fs, fo = despike_guess(depth)
    entry = {"code": code, "name": site_loc.get("locationName") or code}
    if codes["CTD"] != code:
        entry["ctd_code"] = codes["CTD"]
    if codes["OXYSENSOR"] != code:
        entry["oxy_code"] = codes["OXYSENSOR"]
    entry.update({
        "depth_m": int(round(depth)),
        "despike_floor_salinity": fs,
        "despike_floor_O2": fo,
        "lat": round(float(lat), 6),
        "lon": round(float(lon), 6),
        "pressure_dbar": pressure(float(depth), float(lat)),
        "instrument_changes": changes,
    })

    first = deps["CTD"][0]["begin"][:10]
    print(f"\nFirst CTD data: {first}  -> use  \"{code}\": \"{first}\"  in the build script's SITES"
          + (f"  (CTD {codes['CTD']}, oxygen {codes['OXYSENSOR']})" if "ctd_code" in entry or "oxy_code" in entry else ""))
    print(f"{len(changes)} instrument changes\n")
    text = json.dumps(entry, indent=2, ensure_ascii=False)
    print(text)
    out = HERE / f"site_entry_{code}.json"
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {out.name}. The name is ONC's; shorten it if you like. "
          "The despike floors are a guess by depth.")

    if a.add:
        f = HERE / "sites.json"
        cfg = json.loads(f.read_text(encoding="utf-8"))
        old = next((s for s in cfg["sites"] if s["code"] == code), None)
        shutil.copy(f, f.with_suffix(".json.bak"))
        if old:
            old.update(entry)                # keeps records, masks, notes already there
            print(f"Updated {code} in sites.json")
        else:
            # keep the list ordered shallow to deep
            i = next((k for k, s in enumerate(cfg["sites"]) if s["depth_m"] > entry["depth_m"]), len(cfg["sites"]))
            cfg["sites"].insert(i, entry)
            print(f"Added {code} to sites.json at position {i + 1} (by depth)")
        f.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        missing = [x for x, ok in [(f"history/{code}_hourly_qc.parquet", (HERE / "history" / f"{code}_hourly_qc.parquet").exists()),
                                   ("pre2026_records_godin", "pre2026_records_godin" in (old or entry))] if not ok]
        if missing:
            print(f"monitor.py will skip {code} until the build script has made: {', '.join(missing)} "
                  "(and its rows in baseline_doy.csv).")


if __name__ == "__main__":
    main()
