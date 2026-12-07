
import argparse, importlib.util, json, shutil, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("monitor", HERE / "monitor.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)       # reuse monitor's methods
import matplotlib.pyplot as plt

VARS = ["temperature", "salinity", "O2", "sigma0"]
RECORDS = [("temperature", "temperature", "max"), ("salinity", "salinity", "min"), ("O2", "O2", "max"),
           ("O2_min", "O2", "min"), ("sigma0", "sigma0", "min"), ("sigma0_max", "sigma0", "max")]
BASE_YEAR = 2026                    # baseline and records use the years before this
WINDOW = 7                          # ± days for the day-of-year baseline


def utc(x):
    """Timestamp in UTC from a string with or without a time zone (e.g. "2026-11-11T10:30:00Z")."""
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def download(s, start, end, tok, cache_dir, refetch=False):
    """10-minute raw (good-flag) T, S, O2 for start..end, fetched a year at a time and cached."""
    f = cache_dir / f"{s['code']}_10min_raw.parquet"
    old = None if refetch or not f.exists() else pd.read_parquet(f)
    a = start if old is None or not len(old) else max(start, old.index.max().to_pydatetime() - pd.Timedelta("1D"))
    ctd_code, oxy_code = s.get("ctd_code", s["code"]), s.get("oxy_code", s["code"])
    df = old if old is not None else pd.DataFrame(columns=["T", "S", "O2"], dtype=float,
                                                  index=pd.DatetimeIndex([], tz="UTC"))
    while a < end:
        b = min(datetime(a.year + 1, 1, 1, tzinfo=timezone.utc), end)
        print(f"  {s['code']}: {a:%Y-%m-%d} – {b:%Y-%m-%d}  (CTD {ctd_code}, oxygen {oxy_code})", flush=True)
        ctd = m.fetch(ctd_code, "CTD", ["temperature", "salinity"], a, b, tok)
        oxy = m.fetch(oxy_code, "OXYSENSOR", ["oxygen_corrected"], a, b, tok)
        new = pd.concat([ctd, oxy], axis=1) if len(oxy) else ctd
        for c in ["T", "S", "O2"]:
            if c not in new:
                new[c] = np.nan
        new = new[["T", "S", "O2"]].astype(float)
        df = pd.concat([df[df.index < a], new]) if len(df) else new
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_parquet(f)                  # saved after every year: an interrupted run resumes here
        a = b
    return df[(df.index >= start) & (df.index < end)]


def make_history(raw, s, end):
    """Despiked 10-min data -> hourly means at hour centres, as in the existing history files."""
    clean = m.clean_live(raw, s)
    removed = raw.notna() & clean.isna()
    h = clean.rename(columns={"T": "temperature", "S": "salinity"})[["temperature", "salinity", "O2"]]
    h = h.resample("1h").mean()
    h.index = h.index + pd.Timedelta("30min")
    h = h[h.index < end].dropna(how="all")
    for mk in s.get("masks_history", []):
        t0, t1 = utc(mk["start"]), utc(mk["end"]) if mk.get("end") else h.index.max()
        for v in mk["vars"]:
            h.loc[(h.index >= t0) & (h.index <= t1), v] = np.nan
    h.index.name = "t"; h.columns.name = "var"
    return h.astype("float32"), removed


def daily(h, s):
    """Tide-removed noon values of each variable, years before BASE_YEAR, baseline_exclude removed."""
    h = m.add_sigma0(h.astype(float), s)
    out = {}
    for v in VARS:
        x = h[v].dropna()
        d = m.noon(m.godin(x)) if len(x) > 100 else pd.Series(dtype=float)
        d = d[d.index < utc(f"{BASE_YEAR}-01-01")]
        for ex in s.get("baseline_exclude", []):
            t0 = utc(ex["start"])
            t1 = utc(ex["end"]) if ex.get("end") else d.index.max()
            d = d[(d.index < t0) | (d.index > t1)]
        out[v] = d
    return out


def make_baseline(code, D):
    rows = []
    for v in VARS:
        d = D[v]
        doy, vals = d.index.dayofyear.to_numpy(), d.to_numpy()
        for k in range(1, 367):
            dist = np.abs(doy - k); dist = np.minimum(dist, 366 - dist)
            w = vals[dist <= WINDOW]
            rows.append((code, v, k, round(float(w.mean()), 4) if len(w) else np.nan,
                         round(float(w.std(ddof=1)), 4) if len(w) > 1 else np.nan))
    return pd.DataFrame(rows, columns=["code", "var", "doy", "mean", "sd"])


def make_records(D):
    rec = {}
    for key, v, stat in RECORDS:
        d = D[v]
        if len(d):
            t = d.idxmax() if stat == "max" else d.idxmin()
            rec[key] = {"stat": stat, "value": round(float(d[t]), 3), "date": t.strftime("%Y-%m-%d")}
    return rec


def check_plot(s, h, removed, out):
    h = m.add_sigma0(h.astype(float), s)
    units = {"temperature": "°C", "salinity": "PSS-78", "O2": "ml/l", "sigma0": "kg m⁻³"}
    fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    for ax, v in zip(axs, VARS):
        x = h[v].dropna()
        xh = x.asfreq("1h") if len(x) else x        # NaN in gaps, so lines break there
        ax.plot(xh.index, xh, color="0.65", lw=0.3, label="hourly")
        if len(x) > 100:
            g = m.godin_segmented(h[v], m.change_times(s, v))
            ax.plot(g.index, g, color=m.EV, lw=0.8, label="tide-removed")
        col = {"salinity": "S", "O2": "O2"}.get(v)
        if col is not None and removed is not None and removed[col].any():
            n = int(removed[col].sum())
            t = removed.index[removed[col]]
            yv = x.reindex(t.floor("h") + pd.Timedelta("30min"))
            ax.plot(t, yv, "x", color="k", ms=3, label=f"{n} 10-min spikes removed")
        for c in m.change_times(s, v if v != "temperature" else "salinity"):
            ax.axvline(c, color=m.CHG, ls=":", lw=0.8)
        for ex in s.get("baseline_exclude", []):
            ax.axvspan(utc(ex["start"]),
                       utc(ex["end"]) if ex.get("end") else x.index.max(),
                       color="0.85", zorder=0, label="left out of baseline")
        ax.set_ylabel(f"{v} ({units[v]})")
        ax.legend(fontsize=6.5, loc="upper left", ncol=4, frameon=False)
    axs[0].set_title(f"{s['name']} ({s['code']}): build check. Dotted lines: instrument changes", fontsize=9)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("codes", nargs="+", help="site codes in sites.json, e.g. DIIP KVIP")
    ap.add_argument("--end", default="2026-11-06 18:00", help="history cut-off, UTC (default: 2026-11-06 18:00)")
    ap.add_argument("--from-history", action="store_true", help="no download: rebuild baseline and records from the history file")
    ap.add_argument("--refetch", action="store_true", help="download again instead of resuming the cached download")
    a = ap.parse_args()

    f_cfg, f_base = HERE / "sites.json", HERE / "baseline_doy.csv"
    cfg = json.loads(f_cfg.read_text(encoding="utf-8"))
    base = pd.read_csv(f_base)
    end = utc(a.end).to_pydatetime()
    (HERE / "history").mkdir(exist_ok=True)
    cache_dir = HERE / "build_cache"; cache_dir.mkdir(exist_ok=True)
    tok = None if a.from_history else m.token()
    shutil.copy(f_cfg, f_cfg.with_suffix(".json.bak")); shutil.copy(f_base, f_base.with_suffix(".csv.bak"))

    for code in [c.upper() for c in a.codes]:
        s = next((x for x in cfg["sites"] if x["code"] == code), None)
        if s is None:
            sys.exit(f"{code} is not in sites.json: add it first with Get_Site_Info.py --add")
        print(f"\n{code}: {s['name']}")
        hf = HERE / "history" / f"{code}_hourly_qc.parquet"
        if a.from_history:
            if not hf.exists():
                sys.exit(f"{hf.name} does not exist: run without --from-history first")
            h, removed = pd.read_parquet(hf), None
        else:
            if not s.get("history_start"):
                sys.exit(f"{code} has no history_start in sites.json (the first CTD date from Get_Site_Info.py)")
            start = utc(s["history_start"]).to_pydatetime()
            raw = download(s, start, end, tok, cache_dir, a.refetch)
            if not raw["T"].notna().any():
                sys.exit(f"{code}: no temperature data from ONC. Check ctd_code in sites.json")
            h, removed = make_history(raw, s, pd.Timestamp(end))
            h.to_parquet(hf)
            print(f"  history: {len(h)} hours, {h.index.min():%Y-%m-%d} – {h.index.max():%Y-%m-%d %H:%M}; "
                  + ", ".join(f"{v} {h[v].notna().mean():.0%}" for v in h.columns) + " of hours valid")
            for col, v in [("S", "salinity"), ("O2", "O2")]:
                n = int(removed[col].sum())
                if n:
                    print(f"  removed {n} isolated {v} spikes (10-min values)")
        D = daily(h, s)
        years = {v: sorted(set(D[v].index.year)) for v in VARS}
        print("  baseline years: " + "; ".join(f"{v} {len(y)} ({y[0]}–{y[-1]})" if y else f"{v} none" for v, y in years.items()))
        if s.get("baseline_exclude"):
            print("  left out of baseline and records: "
                  + "; ".join(f"{e['start']} – {e.get('end') or 'end'}" for e in s["baseline_exclude"]))
        base = pd.concat([base[base.code != code], make_baseline(code, D)], ignore_index=True)
        s["pre2026_records_godin"] = make_records(D)
        s["history_start"] = h.index.min().strftime("%Y-%m-%d")
        s["history_end"] = h.index.max().strftime("%Y-%m-%d %H:%M")
        r = s["pre2026_records_godin"]
        print("  records: " + "; ".join(f"{k} {r[k]['value']} ({r[k]['date']})" for k in r))
        check_plot(s, h, removed, HERE / f"build_check_{code}.png")
        print(f"  check plot: build_check_{code}.png")

    old = pd.read_csv(f_base)
    keys = list(dict.fromkeys(zip(old.code, old["var"])))
    keys += [k for k in dict.fromkeys(zip(base.code, base["var"])) if k not in keys]
    rank = {k: i for i, k in enumerate(keys)}
    base = (base.assign(_k=[rank[k] for k in zip(base.code, base["var"])])
                .sort_values(["_k", "doy"], kind="stable").drop(columns="_k"))
    crlf = b"\r\n" in f_base.read_bytes()[:200]           # keep the file's line endings
    base.to_csv(f_base, index=False, lineterminator="\r\n" if crlf else "\n")
    text = json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"
    nl = "\r\n" if b"\r\n" in f_cfg.read_bytes()[:200] else "\n"
    f_cfg.write_bytes(text.replace("\n", nl).encode("utf-8"))
    print("\nUpdated sites.json and baseline_doy.csv (backups: .bak). Look at the check plots, then run monitor.py.")


if __name__ == "__main__":
    main()
