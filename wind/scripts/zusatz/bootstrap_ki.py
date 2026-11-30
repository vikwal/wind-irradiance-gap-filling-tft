"""Block-Bootstrap der gepaarten Marge (Konferenzgutachten 2026-11-30, R2-M6/R3).
Gezogen werden gemeinsam Stationscluster (k-Means auf Koordinaten) und
Kalenderwochen. Je Ziehung Skill je Station neu, Median ueber Stationen der
gepaarten Differenz TFT minus Gegner, in Skill und RMSE."""
import sys, glob, json, numpy as np, pandas as pd
from scipy.cluster.vq import kmeans2
reihen, muster, ref, k, stationen_csv, aus = sys.argv[1:7]
k = int(k); B = 2000; rng = np.random.default_rng(20261130)
st = pd.read_csv(stationen_csv); st["sid"] = st["Stations_id"].astype(str).str.zfill(5)
st = st.drop_duplicates("sid").set_index("sid")
gegner = {"bigru": "y_dong", "gbm": "y_gbm"}
erg = {}
for pfad in sorted(glob.glob(f"{reihen}/{muster}")):
    d0 = pd.read_parquet(pfad)
    ziele = d0["ziel"].unique() if "ziel" in d0 else [None]
    lab = pfad.split("_L")[-1].replace(".parquet", "").replace(".0", "")
    for z in ziele:
        d = d0 if z is None else d0[d0.ziel == z]
        d = d.dropna(subset=["y_obs", "y_modell", ref] + list(gegner.values()))
        sids = np.array(sorted(d.station_id.unique()))
        xy = st.loc[sids, ["geoBreite", "geoLaenge"]].to_numpy(float)
        xy[:, 1] *= np.cos(np.deg2rad(51))
        np.random.seed(0)
        _, cl = kmeans2(xy, k, minit="++", seed=0)
        s_idx = pd.Series(np.arange(len(sids)), index=sids)[d.station_id].to_numpy()
        woche = pd.to_datetime(d.zeit).dt.tz_localize(None).dt.to_period("W").astype(str)
        w_codes, w_idx = np.unique(woche, return_inverse=True)
        S, W = len(sids), len(w_codes)
        def sse(col):
            M = np.zeros((S, W)); np.add.at(M, (s_idx, w_idx), (d[col].to_numpy() - d.y_obs.to_numpy()) ** 2); return M
        N = np.zeros((S, W)); np.add.at(N, (s_idx, w_idx), 1.0)
        E = {m: sse(c) for m, c in {"tft": "y_modell", "ref": ref, **gegner}.items()}
        def kennz(cw, vw):
            n = N @ vw; ok = (n > 0) & (cw[cl] > 0)
            r = {m: np.sqrt((E[m] @ vw)[ok] / n[ok]) for m in E}
            gw = cw[cl][ok]; out = {}
            for g in gegner:
                ds = (1 - r["tft"] / r["ref"]) - (1 - r[g] / r["ref"])
                dr = r[g] - r["tft"]
                out[g] = (wmed(ds, gw), wmed(dr, gw))
            return out
        def wmed(x, w):
            o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, c[-1] / 2)]
        punkt = kennz(np.ones(k), np.ones(W))
        boot = {g: [] for g in gegner}
        for _ in range(B):
            cw = np.bincount(rng.integers(0, k, k), minlength=k).astype(float)
            vw = np.bincount(rng.integers(0, W, W), minlength=W).astype(float)
            for g, v in kennz(cw, vw).items(): boot[g].append(v)
        schl = f"{z or 'ws'}|L{lab}"; erg[schl] = {}
        for g in gegner:
            b = np.array(boot[g])
            erg[schl][g] = {"skill": punkt[g][0], "skill_ki95": np.percentile(b[:, 0], [2.5, 97.5]).tolist(),
                            "rmse": punkt[g][1], "rmse_ki95": np.percentile(b[:, 1], [2.5, 97.5]).tolist()}
            e = erg[schl][g]
            print(f"{schl:10s} TFT-{g:5s} Skill {e['skill']:+.4f} [{e['skill_ki95'][0]:+.4f}, {e['skill_ki95'][1]:+.4f}]  "
                  f"RMSE {e['rmse']:+.3f} [{e['rmse_ki95'][0]:+.3f}, {e['rmse_ki95'][1]:+.3f}]  (S={S}, W={W}, k={k})", flush=True)
json.dump(erg, open(aus, "w"), indent=1)
