"""Local sensitivity check (no LLM calls): leak band 200-1,000 Hz versus 300-1,500 Hz.

1. Recompute each retained recording's Welch PSD (same settings) and the power share in both bands.
2. Rebuild deployment features (mean leak-band ratio, persistence with the 0.35 threshold).
3. Refit the leave-one-site-out random forest tool (100 trees, balanced, seed 42, unscaled) on both versions.
4. Proxy only: apply each auditor's recorded adjustment to the new forest score. This assumes the auditors would have made the
   same adjustments with the new evidence, which a fresh LLM run would be needed to confirm.
Also draws the diagnostic figure for logger 14.2. Outputs go to derived/v13_band (private, not for the repository)."""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
import scipy.io.wavfile as wav, scipy.signal as signal
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; DATA = ROOT.parent / "Data"; OUT = ROOT / "derived" / "v13_band"; OUT.mkdir(exist_ok=True)
f = pd.read_csv(ROOT / "derived/v3/features_v3.csv"); f = f[f.quality_keep == 1].copy()
cache = OUT / "recording_bands.csv"
if cache.exists():
    b = pd.read_csv(cache)
else:
    rows = []
    for r in f.itertuples():
        sr, a = wav.read(DATA / r.district / r.filename); a = a.astype(np.float32); a -= a.mean()
        nper = min(1024, len(a)); fr, psd = signal.welch(a, fs=sr, nperseg=nper, noverlap=nper // 2); tot = psd.sum() + 1e-12
        rows.append(dict(district=r.district, filename=r.filename, r200_1000=float(psd[(fr >= 200) & (fr < 1000)].sum() / tot),
                         r300_1500=float(psd[(fr >= 300) & (fr < 1500)].sum() / tot)))
    b = pd.DataFrame(rows); b.to_csv(cache, index=False)
f = f.merge(b, on=["district", "filename"])
print("check stored vs recomputed 200-1000 ratio, max abs diff:", round(float((f.leak_band_ratio - f.r200_1000).abs().max()), 4))
f["base_logger"] = f.logger_id.astype(str).str.replace(r"[a-zA-Z]", "", regex=True); f["deploy_id"] = f.district + "_L" + f.base_logger
dep = pd.read_csv(ROOT / "derived/v3/deployments_v3.csv").set_index("deploy_id")
for band in ("r200_1000", "r300_1500"):
    g = f.groupby("deploy_id")
    dep[f"mean_{band}"] = g[band].mean()
    dep[f"pers_{band}"] = g.apply(lambda x: float((x.groupby("rec_date")[band].median() >= 0.35).mean()))
    dep[f"stat_{band}"] = g[band].mean() / (g[band].std(ddof=0) + 1e-9)
dep = dep.reset_index()
BASE = ["mean_rms", "median_rms", "mean_leak_ratio", "persistence_ratio", "stationarity_index", "transient_ratio", "mean_flatness", "mean_centroid", "mean_env_var"]
def lodo(feats):
    p = np.zeros(len(dep))
    for t in dep.district.unique():
        tr, te = dep.district != t, dep.district == t
        m = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42).fit(dep.loc[tr, feats], dep.label[tr])
        p[te.values] = m.predict_proba(dep.loc[te, feats])[:, 1]
    return p
y = dep.label.values
def met(p):
    pr = p >= .5; tp = int((pr & (y == 1)).sum()); fp = int((pr & (y == 0)).sum()); fn = int((~pr & (y == 1)).sum())
    return dict(AUC=round(roc_auc_score(y, p), 3), F1=round(2 * tp / (2 * tp + fp + fn), 3), FP=fp, FN=fn)
dep["mean_leak_ratio_300"] = dep["mean_r300_1500"]; dep["persistence_300"] = dep["pers_r300_1500"]; dep["stationarity_300"] = dep["stat_r300_1500"]
F300 = ["mean_rms", "median_rms", "mean_leak_ratio_300", "persistence_300", "stationarity_300", "transient_ratio", "mean_flatness", "mean_centroid", "mean_env_var"]
p200, p300 = lodo(BASE), lodo(F300)
site = pd.read_csv(ROOT / "derived/v12_final/site_level.csv").set_index("anon")
dep["anon"] = dep["anon"]; tool = dep.anon.map(site["p_Random forest (tool used by H2)"]).values
res = {"RF tool as audited (stored)": met(tool), "RF refit, 200-1,000 Hz": met(p200), "RF refit, 300-1,500 Hz": met(p300)}
for c, nm in [("mean_r200_1000", "leak-band ratio alone, 200-1,000 Hz"), ("mean_r300_1500", "leak-band ratio alone, 300-1,500 Hz"),
              ("pers_r200_1000", "persistence alone, 200-1,000 Hz"), ("pers_r300_1500", "persistence alone, 300-1,500 Hz")]:
    res[nm] = {"AUC": round(roc_auc_score(y, dep[c]), 3)}
lg = lambda p: np.log(np.clip(p, .02, .98) / (1 - np.clip(p, .02, .98)))
for m in ["Claude Opus 5.5", "GPT-6 Codex", "Gemini 4 Hydrogen"]:
    a = dep.anon.map(site[f"a_{m}"]).values
    res[f"Proxy: {m} adjustments on 300-1,500 Hz forest"] = met(1 / (1 + np.exp(-(lg(p300) + .7 * a))))
for k, v in res.items(): print(f"{k:55s} {v}")
json.dump(res, open(OUT / "band_sensitivity.json", "w"), indent=1)
n2 = dep.set_index("anon").loc["N2"]
print("logger 14.2: 200-1000 ratio %.2f persistence %.2f | 300-1500 ratio %.2f persistence %.2f | forest 200: %.2f 300: %.2f" % (
    n2.mean_r200_1000, n2.pers_r200_1000, n2.mean_r300_1500, n2.pers_r300_1500, p200[dep.anon.values == "N2"][0], p300[dep.anon.values == "N2"][0]))

# ---- logger 14.2 figure
g = f[f.deploy_id == n2.name if False else f.deploy_id == dep.set_index("anon").loc["N2", "deploy_id"]].sort_values(["rec_date", "filename"])
spec = []
for r in g.itertuples():
    sr, a = wav.read(DATA / r.district / r.filename); a = a.astype(np.float32); a -= a.mean()
    fr, psd = signal.welch(a, fs=sr, nperseg=1024, noverlap=512); spec.append(psd / psd.sum())
spec = np.array(spec)
lk = f[(f.label == 1) & (f.district != g.district.iloc[0])].sample(400, random_state=1)
ref = []
for r in lk.itertuples():
    sr, a = wav.read(DATA / r.district / r.filename); a = a.astype(np.float32); a -= a.mean()
    _, psd = signal.welch(a, fs=sr, nperseg=1024, noverlap=512); ref.append(psd / psd.sum())
ref = np.median(np.array(ref), axis=0)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
ax[0].semilogy(fr, np.median(spec, axis=0), color="#C0392B", lw=2, label="Logger 14.2, median of nights")
ax[0].semilogy(fr, ref, color="#555", lw=1.5, ls="--", label="Leaking deployments at other sites")
ax[0].axvspan(200, 1000, color="#1F6FD1", alpha=.12, label="200 to 1,000 Hz"); ax[0].axvspan(300, 1500, color="#E7A93B", alpha=.12, label="300 to 1,500 Hz")
ax[0].set(xlabel="Frequency (Hz)", ylabel="Normalised power", title="Average spectrum"); ax[0].legend(fontsize=8)
sr, a = wav.read(DATA / g.district.iloc[len(g) // 2] / g.filename.iloc[len(g) // 2]); a = a.astype(np.float32) - a.mean()
fs_, ts, S = signal.spectrogram(a, fs=sr, nperseg=512, noverlap=384)
ax[1].pcolormesh(ts, fs_, 10 * np.log10(S + 1e-12), shading="auto", cmap="magma"); ax[1].set(xlabel="Time (s)", ylabel="Frequency (Hz)", title="Spectrogram, one 10 s night recording")
ax[1].axhline(1000, color="w", ls="--", lw=1); ax[1].axhline(200, color="w", ls="--", lw=1)
im = ax[2].imshow(10 * np.log10(spec.T + 1e-12), aspect="auto", origin="lower", extent=[0, len(spec), 0, fr[-1]], cmap="magma")
ax[2].set(xlabel="Recording (ordered by night)", ylabel="Frequency (Hz)", title=f"Spectra of all {len(spec)} recordings")
ax[2].axhline(1000, color="w", ls="--", lw=1); ax[2].axhline(200, color="w", ls="--", lw=1)
plt.tight_layout(); plt.savefig(OUT / "logger_14_2.png", dpi=110); print("figure saved")
