"""Exploratory follow-up (requested by the author after seeing the band sensitivity check): leak band 250-1,200 Hz.

Rebuilds the leak-band ratio, persistence and stationarity with 250-1,200 Hz, refits the leave-one-site-out random forest
for all 15 sites, and writes blind H2 packets (same prompt, same anonymised codes and order) for the three sites that contain
logger 14.2 and the four leaks missed by the original forest (sites 4, 9 and 14). Every deployment of each site is included,
so the auditor cannot tell which cases motivated the rerun. Outputs: derived/v13_band/ (private)."""
import json, copy, warnings
from pathlib import Path
import numpy as np, pandas as pd
import scipy.io.wavfile as wav, scipy.signal as signal
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; DATA = ROOT.parent / "Data"; OUT = ROOT / "derived" / "v13_band"; (OUT / "inputs").mkdir(parents=True, exist_ok=True)
LO, HI, THR = 250, 1200, 0.35
f = pd.read_csv(ROOT / "derived/v3/features_v3.csv"); f = f[f.quality_keep == 1].copy()
cache = OUT / "recording_band_250_1200.csv"
if cache.exists(): b = pd.read_csv(cache)
else:
    rows = []
    for r in f.itertuples():
        sr, a = wav.read(DATA / r.district / r.filename); a = a.astype(np.float32); a -= a.mean()
        nper = min(1024, len(a)); fr, psd = signal.welch(a, fs=sr, nperseg=nper, noverlap=nper // 2)
        rows.append(dict(district=r.district, filename=r.filename, r_band=float(psd[(fr >= LO) & (fr < HI)].sum() / (psd.sum() + 1e-12))))
    b = pd.DataFrame(rows); b.to_csv(cache, index=False)
f = f.merge(b, on=["district", "filename"])
f["base_logger"] = f.logger_id.astype(str).str.replace(r"[a-zA-Z]", "", regex=True); f["deploy_id"] = f.district + "_L" + f.base_logger
d = pd.read_csv(ROOT / "derived/v3/deployments_v3.csv").set_index("deploy_id")
g = f.groupby("deploy_id")
d["mean_leak_ratio"] = g.r_band.mean()
d["persistence_ratio"] = g.apply(lambda x: float((x.groupby("rec_date").r_band.median() >= THR).mean()))
d["stationarity_index"] = g.r_band.mean() / (g.r_band.std(ddof=0) + 1e-9)
d = d.reset_index()
FEATS = ["mean_rms", "median_rms", "mean_leak_ratio", "persistence_ratio", "stationarity_index", "transient_ratio", "mean_flatness", "mean_centroid", "mean_env_var"]
LABEL = {"mean_rms": "mean RMS", "median_rms": "median RMS", "mean_leak_ratio": "leak-band ratio", "persistence_ratio": "nightly persistence",
         "stationarity_index": "stationarity index", "transient_ratio": "transient ratio", "mean_flatness": "spectral flatness",
         "mean_centroid": "spectral centroid", "mean_env_var": "envelope variance"}
BANDS = [("fr_b1", "0-200 Hz"), ("fr_b2", "200-600 Hz"), ("fr_b3", "600-1000 Hz"), ("fr_b4", "1000-1500 Hz"), ("fr_b5", "1500-2048 Hz")]
REFC = [("mean_leak_ratio", "leak-band ratio"), ("mean_centroid", "spectral centroid (Hz)"), ("persistence_ratio", "nightly persistence"),
        ("transient_ratio", "transient ratio"), ("mean_flatness", "spectral flatness"), ("mean_rms", "mean RMS (counts)")]
r3 = lambda x, n=3: round(float(x), n)
def rf(): return RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
def ref_table(tr):
    o = {}
    for lab, nm in [(1, "leaking"), (0, "sound")]:
        s = tr[tr.label == lab]; o[nm] = {"n_deployments": int(len(s))}
        for c, cn in REFC:
            q = np.percentile(s[c], [25, 50, 75]); o[nm][cn] = {"median": r3(q[1]), "IQR": [r3(q[0]), r3(q[2])]}
    return o
def band_profile(tr):
    return {nm: {"median_fraction_leaking": r3(tr[tr.label == 1][c].median()), "median_fraction_sound": r3(tr[tr.label == 0][c].median()),
                 "single_band_AUC": r3(roc_auc_score(tr.label, tr[c]), 2)} for c, nm in BANDS}
def inner_reliability(tr):
    p = np.zeros(len(tr)); trd = tr.district.values
    for t in np.unique(trd):
        m = trd == t; p[m] = rf().fit(tr.loc[~m, FEATS], tr.label[~m]).predict_proba(tr.loc[m, FEATS])[:, 1]
    y = tr.label.values; bins = [0, .2, .4, .6, .8, 1.0001]; tab = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi); tab.append({"rf_probability_bin": f"{lo:.1f}-{min(hi, 1):.1f}", "n_deployments": int(m.sum()), "fraction_truly_leaking": (r3(y[m].mean(), 2) if m.sum() else None)})
    return {"inner_leave_one_zone_out_AUC": r3(roc_auc_score(y, p), 2), "inner_accuracy": r3(((p >= .5) == y).mean(), 2), "reliability_table": tab}

INSTR = json.load(open(ROOT / "derived/v5/inputs/H2_A.json", encoding="utf-8"))["instructions"]   # identical prompt
p_all = {}
for dist in d.district.unique():
    tr = d[d.district != dist].reset_index(drop=True); te = d[d.district == dist].reset_index(drop=True)
    m = rf().fit(tr[FEATS], tr.label); base = m.predict_proba(te[FEATS])[:, 1]
    for a_, p_ in zip(te.anon, base): p_all[a_] = float(p_)
    z = te.zone.iloc[0]
    if z not in ("D", "I", "N"): continue
    med = tr[FEATS].median(); sc = StandardScaler().fit(tr[FEATS]); Xtr = sc.transform(tr[FEATS]); Xte = sc.transform(te[FEATS])
    order = [s["site"] for s in json.load(open(ROOT / f"derived/v5/inputs/H2_{z}.json", encoding="utf-8"))["input"]["sites"]]
    sites = {}
    for i, s in te.iterrows():
        contrib = []
        for c in FEATS:
            x = te.loc[[i], FEATS].copy(); x[c] = med[c]; contrib.append((c, float(base[i] - m.predict_proba(x)[:, 1][0])))
        contrib.sort(key=lambda t: -abs(t[1]))
        peers = te[te.deploy_id != s.deploy_id]; peer_like = int(((peers.mean_leak_ratio >= THR) & (peers.persistence_ratio >= 0.5)).sum())
        dd = np.linalg.norm(Xtr - Xte[i], axis=1); nn = np.argsort(dd)[:5]
        cases = [dict(outcome="leaking" if tr.label[j] == 1 else "sound", distance=r3(dd[j], 2), leak_band_ratio=r3(tr.mean_leak_ratio[j]), persistence=r3(tr.persistence_ratio[j]),
                      transient_ratio=r3(tr.transient_ratio[j], 2), centroid_Hz=r3(tr.mean_centroid[j], 0), mean_rms=r3(tr.mean_rms[j], 0), n_nights=int(tr.n_nights[j])) for j in nn]
        sites[s.anon] = {"site": s.anon,
            "random_forest": {"leak_probability": r3(base[i], 2), "local_explanation_top_features": [{"feature": LABEL[c], "site_value": r3(s[c]), "training_median": r3(med[c]), "effect_on_probability": r3(v)} for c, v in contrib[:4]]},
            "perception_tool_output": dict(n_recordings=int(s.n_recordings), mean_rms_counts=r3(s.mean_rms, 1), band_energy_fractions={nm: r3(s[c]) for c, nm in BANDS},
                                           leak_band_ratio_250_1200Hz=r3(s.mean_leak_ratio), spectral_centroid_Hz=r3(s.mean_centroid, 1), spectral_spread_Hz=r3(s.mean_spread, 1),
                                           wiener_spectral_flatness=r3(s.mean_flatness, 4), envelope_variance_median=r3(s.mean_env_var)),
            "temporal_tool_output": dict(n_nights=int(s.n_nights), nightly_persistence_ratio=r3(s.persistence_ratio), transient_ratio_p95_over_median_rms=r3(s.transient_ratio, 2), stationarity_index=r3(s.stationarity_index, 2)),
            "spatial_tool_output": dict(n_peer_sites_in_same_zone=int(len(peers)), n_peer_sites_with_leak_like_signature=peer_like, note="Peer sites share the same zone. Distances to any leak are unknown at survey time."),
            "similar_cases_from_other_zones": cases}
    out = {"zone": z, "reference_from_other_zones": ref_table(tr), "data_derived_band_profile": band_profile(tr),
           "random_forest_reliability_on_other_zones": inner_reliability(tr), "sites": [sites[k] for k in order]}
    json.dump(dict(instructions=INSTR, input=out), open(OUT / "inputs" / f"H2b_{z}.json", "w"), separators=(",", ":"))
json.dump(p_all, open(OUT / "rf_250_1200.json", "w"), indent=0)
y = d.label.values; p = d.anon.map(p_all).values; pr = p >= .5
tp = int((pr & (y == 1)).sum()); fp = int((pr & (y == 0)).sum()); fn = int((~pr & (y == 1)).sum())
print("forest 250-1200 Hz, all 70: AUC %.3f F1 %.3f FP %d FN %d | ratio alone AUC %.3f | persistence alone AUC %.3f" % (
    roc_auc_score(y, p), 2 * tp / (2 * tp + fp + fn), fp, fn, roc_auc_score(y, d.mean_leak_ratio), roc_auc_score(y, d.persistence_ratio)))
for a_ in ["N2", "I1", "I2", "I5", "D1"]:
    r = d.set_index("anon").loc[a_]; print(a_, "ratio %.2f persistence %.2f forest %.2f" % (r.mean_leak_ratio, r.persistence_ratio, p_all[a_]))
