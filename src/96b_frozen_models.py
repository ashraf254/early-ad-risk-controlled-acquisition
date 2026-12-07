"""
Experiment 96b (revision V5): frozen-model design, ablations and stage-wise risks.

Answers the reviewer's points on (i) out-of-fold predictions coming from different models, (ii) MRI
harmonisation fitted on all participants, (iii) temporal validation not independent of policy calibration,
(iv) the missing architecture ablation, and (v) the comparison of SurvFormer + Learn-then-Test with
classical models + Learn-then-Test.

Design F (internal, frozen): ADNI participants are split ONCE per repeat, before any fitting, into
  train 60% | calibration 20% | test 20%   (stratified by baseline diagnosis x event; R repeats, default 5).
  MRI W-scores are fitted on CN participants of the TRAINING split only. Every model is trained on the
  training split only and then FROZEN; calibration and test participants never enter training, scaling or
  harmonisation. Policies are calibrated on the calibration split and evaluated on the test split (Exp 96c).
Design T (temporal): ADNI1 + ADNI-GO/2 only -> train 80% | calibration 20%; test ADNI3. Neither the model nor the
  policy margins see ADNI3.
Design E (external): the frozen models of design F (each repeat) applied to NACC (stages T0-T2).
  NACC MRI W-scores use NACC's own CN participants as reference (outcome-free, unsupervised harmonisation).

Models (all trained on CN + MCI of the training split; MCI is evaluated as the primary population):
  survformer        full model (feature tokens, learned missing tokens, stage-structured masking + modality
                    dropout, 5-member ensemble)
  survformer_1seed  first member only (ensemble ablation)
  no_stage_mask     modality dropout only, no stage-structured masking
  no_missing_token  missing features enter as the training mean (zero token input), no learned missing token
  mlp               2-layer MLP on [z, missing mask] with the same survival head and training scheme
  cox_stage         stage-specific ridge Cox models (one per stage, median imputation + missing indicators)
  cox_unified       one ridge Cox model on all features + missing indicators; later stages hidden at prediction
Stages: T0 demographics+APOE; T1 +cognition; T2 +MRI; T3_any +all available biomarkers; T3_plasma, T3_pet,
T3_csf (only that biomarker revealed); T1/T2 also without CDR-SB and FAQ (criterion contamination).

Writes data/processed/v5_predictions[_winXX].csv (participant-level, stays on this computer).
V10 (code audit): MRI predictor date = actual FreeSurfer scan date (96a); for the no-CDR/FAQ and cognitive-test-only stages
SurvFormer is RETRAINED without those inputs (restricted models), the full model with the inputs hidden is reported as
'survformer_masked'; the main run (R repeats, ablate=1, no mode) also writes training-split predictions (role 'train') and
2-fold cross-fitted training predictions (role 'train_cf') used only to ORDER candidate policies in Exp 96c.

Usage: python 96b_frozen_models.py [R=5] [ablate=1] [WIN tag, e.g. 90 or fixlm180, 0 for none] [mode: coxonly | addtrain | harm_strict | harm_subset]
"""
import sys, time, warnings, platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import sklearn
import hashlib
from sklearn.model_selection import train_test_split
import amy_common as A

warnings.filterwarnings("ignore")
T0_ = time.time()
ROOT = Path(__file__).resolve().parents[1]
R = int(sys.argv[1]) if len(sys.argv) > 1 else 5
ABLATE = (int(sys.argv[2]) if len(sys.argv) > 2 else 1) == 1
WIN = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] not in ("", "0") else ""
MODE = sys.argv[4] if len(sys.argv) > 4 else ""
COXONLY = MODE == "coxonly"          # refit only the Cox comparators and replace their rows
EXTRAVIEW = MODE == "extraview"      # retrain SurvFormer + Cox and add cognitive-test-only stages (no CDR-SB, FAQ or MCI status)
ADDTRAIN = MODE == "addtrain"        # retrain SurvFormer and add its predictions on the TRAINING split (used only to order candidates)
HARM = MODE[5:] if MODE.startswith("harm_") else ""
FULL = ABLATE and MODE == ""
V11 = MODE == "v11"                  # retrain SurvFormer, MLP and Cox; add training-split predictions for MLP/Cox and the plasma-first stage
NOSTRAT = MODE == "nostrat"          # simple random (unstratified) train/calibration/test splits; SurvFormer + Cox only         # V10 main run: also restricted models, training-split and cross-fitted training predictions   # NACC harmonisation: strict (ADNI training CN parameters) or subset (held-out NACC CN reference)
TAG = (f"_win{WIN}" if WIN.isdigit() else f"_{WIN}") if WIN else ""
OTAG = TAG + (f"_harm_{HARM}" if HARM else "") + ("_nostrat" if NOSTRAT else "")
OUT = A.run_dir(ROOT, "exp96b_frozen_models" + TAG)
PROC = ROOT / "data/processed"
SEED, SEEDS, EPOCHS, BATCH, PATIENCE = 96, 5, 80, 256, 10
EDGES = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, np.inf])
SGRID = np.round(np.arange(0.5, 5.01, 0.5), 2)        # survival saved at these times (years)
torch.set_num_threads(4)
log = A.log
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv
import sksurv
log(f"versions: python {platform.python_version()}, torch {torch.__version__}, scikit-learn {sklearn.__version__}, "
    f"scikit-survival {sksurv.__version__}, numpy {np.__version__}, pandas {pd.__version__}")

XA = pd.read_csv(PROC / f"v5_adni_landmark{TAG}.csv"); XN = pd.read_csv(PROC / f"v5_nacc_landmark{TAG}.csv")
DEMO = ["age", "female", "educ", "e4"]
COG = ["mmse", "moca", "cdrsb", "faq", "lm_imm", "lm_del", "trailsb", "animals", "mci"]
BIO = ["centiloid", "csf_ptau_ab42", "plasma_ptau217"]
MRAW = [c for c in XA.columns if c.startswith("mri_") and c != "mri_icv"]
VOL = [c for c in MRAW if not c.endswith("_thk")]
NOCRIT = {"cdrsb", "faq"}
RESTR = {"noCDRFAQ": NOCRIT, "cogonly": NOCRIT | {"mci"}}   # V10: models TRAINED without these inputs (not only hidden at test)
log(f"ADNI {len(XA)}, NACC {len(XN)}; raw MRI features {len(MRAW)}")


# ---------------------------------------------------------------- harmonisation fitted on a reference set only
def fit_wscore(X, ref):
    P = {}
    for c in MRAW:
        ok = ref & X[c].notna() & (X.mri_icv.notna() if c in VOL else True)
        if ok.sum() < 30:
            continue
        if c in VOL:
            b = np.polyfit(X.mri_icv[ok], X[c][ok], 1); res = X[c][ok] - np.polyval(b, X.mri_icv[ok]); P[c] = ("vol", b, res.std())
        else:
            P[c] = ("thk", X[c][ok].mean(), X[c][ok].std())
    return P


def apply_wscore(X, P, keep):
    Z = pd.DataFrame(index=X.index)
    for c in keep:
        kind, a, s = P[c]
        Z[c] = (X[c] - np.polyval(a, X.mri_icv)) / s if kind == "vol" else (X[c] - a) / s
    return Z


def design_matrix(X, P, keep):
    return pd.concat([X[DEMO + COG + BIO].reset_index(drop=True), apply_wscore(X, P, keep).reset_index(drop=True)], axis=1)


# ---------------------------------------------------------------- SurvFormer and variants
class SurvFormer(nn.Module):
    def __init__(self, F, K, d=32, layers=2, heads=4, drop=0.1, miss_token=True):
        super().__init__()
        self.mt = miss_token
        self.w = nn.Parameter(torch.randn(F, d) * 0.1); self.b = nn.Parameter(torch.zeros(F, d))
        self.miss = nn.Parameter(torch.randn(F, d) * 0.1); self.fid = nn.Parameter(torch.randn(F, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, K))

    def forward(self, x, m):
        x = torch.where(m, x, torch.zeros_like(x))
        tok = x[..., None] * self.w + self.b
        if self.mt:
            tok = torch.where(m[..., None], tok, self.miss.expand_as(tok))
        h = self.enc(torch.cat([self.cls.expand(len(x), -1, -1), tok + self.fid], 1))
        return self.head(h[:, 0])


class MLP(nn.Module):
    def __init__(self, F, K, h=128, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * F, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, h), nn.GELU(), nn.Dropout(drop),
                                 nn.LayerNorm(h), nn.Linear(h, K))

    def forward(self, x, m):
        x = torch.where(m, x, torch.zeros_like(x)); return self.net(torch.cat([x, m.float()], 1))


def nll(logits, kbin, ev):
    K = logits.shape[1]; j = torch.arange(K)[None, :]
    lh, ls = torch.nn.functional.logsigmoid(logits), torch.nn.functional.logsigmoid(-logits)
    return -((ls * (j < kbin[:, None])).sum(1) + ev * (lh * (j == kbin[:, None])).sum(1)).mean()


def to_bins(t):
    return np.clip(np.searchsorted(EDGES, t, side="right") - 1, 0, len(EDGES) - 2)


PDROP = np.array([0.0, 0.15, 0.30, 0.50])


class Ens:
    def __init__(self, X, t, e, feats, groups, arch="survformer", stage_mask=True, seeds=SEEDS):
        self.feats = feats; self.gid = np.array([["demo", "cog", "mri", "bio"].index(groups[c]) for c in feats]); self.groups = groups
        self.seen = (~np.isnan(X)).any(0)
        self.mu = np.where(self.seen, np.nanmean(np.where(self.seen, X, 0.0), 0), 0.0)
        self.sd = np.where(self.seen, np.nanstd(np.where(self.seen, X, 0.0), 0), 1.0) + 1e-6
        Z, M = self._z(X); kb, ev = to_bins(t), e.astype(np.float32); n = len(Z); self.nets = []
        for s in range(seeds):
            torch.manual_seed(SEED + s); rs = np.random.default_rng(SEED + s)
            F, K = len(feats), len(EDGES) - 1
            net = MLP(F, K) if arch == "mlp" else SurvFormer(F, K, miss_token=(arch != "no_missing_token"))
            opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
            va = rs.random(n) < 0.1; tr = np.where(~va)[0]; best, state, wait = np.inf, None, 0
            Zt, Mt, kbt, evt = map(torch.tensor, (Z, M, kb, ev))
            for ep in range(EPOCHS):
                net.train(); rs.shuffle(tr)
                for i in range(0, len(tr), BATCH):
                    b = tr[i:i + BATCH]
                    drop = rs.random((len(b), 4)) < PDROP
                    if stage_mask:
                        st = rs.random(len(b)) < 0.5; lvl = rs.integers(0, 4, len(b))
                        drop[st] = np.arange(4)[None, :] > lvl[st, None]
                    mb = Mt[b] & torch.tensor(~drop[:, self.gid])
                    loss = nll(net(Zt[b], mb), kbt[b], evt[b]); opt.zero_grad(); loss.backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    vl = nll(net(Zt[va], Mt[va]), kbt[va], evt[va]).item()
                if vl < best:
                    best, state, wait = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait >= PATIENCE:
                        break
            net.load_state_dict(state); net.eval(); self.nets.append(net)

    def _z(self, X):
        M = ~np.isnan(X) & self.seen[None, :]; Z = np.where(M, (X - self.mu) / self.sd, 0.0)
        return Z.astype(np.float32), M

    def surv(self, X, show):
        """survival at SGRID per member, only features in `show` revealed: (members, n, len(SGRID))"""
        Z, M = self._z(X); M = M & np.array([c in show for c in self.feats])[None, :]
        out = []
        with torch.no_grad():
            for net in self.nets:
                h = torch.sigmoid(net(torch.tensor(Z), torch.tensor(M))).numpy(); S = np.cumprod(1 - h, 1)
                k = np.searchsorted(EDGES[1:], SGRID, side="right") - 1
                out.append(S[:, np.clip(k, 0, S.shape[1] - 1)])
        return np.stack(out)


class CoxStage:
    """ridge Cox on a fixed feature set, median imputation + missing indicators, standardisation (train only)"""
    def __init__(self, X, t, e, cols):
        cols = [c for c in cols if X[c].notna().any()]                # features never observed in training are dropped
        self.cols = cols; Xc = X[cols].to_numpy(float)
        self.med = np.nan_to_num(np.nanmedian(Xc, 0)); self.ind = np.isnan(Xc).any(0)
        D = self._d(Xc); self.mu, self.sd = D.mean(0), D.std(0) + 1e-6
        self.m = CoxPHSurvivalAnalysis(alpha=1.0, ties="efron").fit((D - self.mu) / self.sd, Surv.from_arrays(e.astype(bool), t))

    def _d(self, Xc):
        miss = np.isnan(Xc); return np.c_[np.where(miss, self.med, Xc), miss[:, self.ind].astype(float)]

    def surv(self, X, hide=()):
        Xc = X[self.cols].to_numpy(float).copy()
        for c in hide:
            if c in self.cols:
                Xc[:, self.cols.index(c)] = np.nan
        sf = self.m.predict_survival_function((self._d(Xc) - self.mu) / self.sd)
        return np.stack([f(SGRID) for f in sf])[None]


def stage_views(feats, mri):
    v = {"T0": set(DEMO), "T1": set(DEMO + COG), "T2": set(DEMO + COG + mri), "T3_any": set(DEMO + COG + mri + BIO),
         "T3_plasma": set(DEMO + COG + mri + ["plasma_ptau217"]), "T3_pet": set(DEMO + COG + mri + ["centiloid"]),
         "T3_csf": set(DEMO + COG + mri + ["csf_ptau_ab42"]),
         "T2p": set(DEMO + COG + ["plasma_ptau217"])}                    # V11: plasma before MRI (cognition -> plasma -> MRI)
    v["T1_noCDRFAQ"] = v["T1"] - NOCRIT; v["T2_noCDRFAQ"] = v["T2"] - NOCRIT
    v["T1_cogonly"] = v["T1"] - NOCRIT - {"mci"}; v["T2_cogonly"] = v["T2"] - NOCRIT - {"mci"}
    if EXTRAVIEW:
        v = {k: x for k, x in v.items() if k.endswith("_cogonly")}
    return v


def predict(models, D, meta, views, role, rep, design, rows, ext=False):
    """survformer rows for the restricted stages come from the restricted models (trained without CDR-SB/FAQ[/MCI]);
    the full model with those inputs hidden at prediction is kept as 'survformer_masked' for comparison"""
    jobs = []
    for name, mdl in models.items():
        if name.startswith("survformer_restricted_"):
            continue
        for st, show in views.items():
            suf = st.split("_", 1)[1] if "_" in st else ""
            if suf in RESTR and name not in ("survformer", "cox_stage", "cox_unified"):
                continue                                                # ablation models: main stages only
            if name == "survformer" and suf in RESTR and f"survformer_restricted_{suf}" in models:
                jobs.append(("survformer", models[f"survformer_restricted_{suf}"], st, show))
                jobs.append(("survformer_masked", mdl, st, show))
            elif name == "survformer" and suf in RESTR:                 # no restricted model in this run: label honestly
                jobs.append(("survformer_masked", mdl, st, show))
            else:
                jobs.append((name, mdl, st, show))
    for name, mdl, st, show in jobs:
            if ext and (st.startswith("T3") or st == "T2p"):
                continue
            if isinstance(mdl, dict):                                   # cox_stage: one model per stage (incl. no-CDR/FAQ)
                S = mdl[st].surv(D)
            elif isinstance(mdl, CoxStage):                             # cox_unified: hide unacquired features
                S = mdl.surv(D, hide=[c for c in mdl.cols if c not in show])
            else:
                S = mdl.surv(D[mdl.feats].to_numpy(float), show)
            Sm = S.mean(0); r3 = 1 - Sm[:, list(SGRID).index(3.0)]
            sd3 = (1 - S[:, :, list(SGRID).index(3.0)]).std(0) if len(S) > 1 else np.zeros(len(r3))
            d = meta.copy(); d["design"], d["rep"], d["role"], d["model"], d["stage"] = design, rep, role, name, st
            d["risk3y"], d["member_sd3y"] = r3, sd3
            for j, g in enumerate(SGRID):
                d[f"S_{g:g}"] = Sm[:, j]
            rows.append(d)


def fit_all(Xtr, ttr, etr, feats, groups, mri):
    t1 = time.time(); X = Xtr[feats].to_numpy(float); M = {}
    if V11 or NOSTRAT:
        v = stage_views(feats, mri)
        M["survformer"] = Ens(X, ttr, etr, feats, groups)
        if V11:
            M["mlp"] = Ens(X, ttr, etr, feats, groups, arch="mlp")
        M["cox_stage"] = {k: CoxStage(Xtr, ttr, etr, [c for c in feats if c in v[k]]) for k in v}
        log(f"    models fitted in {time.time() - t1:.0f}s"); return M
    if not COXONLY:
        M["survformer"] = Ens(X, ttr, etr, feats, groups)
    if ADDTRAIN:
        return {"survformer": M["survformer"]}
    if not COXONLY:
        one = Ens.__new__(Ens); one.__dict__.update(M["survformer"].__dict__); one.nets = M["survformer"].nets[:1]; M["survformer_1seed"] = one
    if ABLATE and not COXONLY and not EXTRAVIEW:
        M["no_stage_mask"] = Ens(X, ttr, etr, feats, groups, stage_mask=False)
        M["no_missing_token"] = Ens(X, ttr, etr, feats, groups, arch="no_missing_token")
        M["mlp"] = Ens(X, ttr, etr, feats, groups, arch="mlp")
    if FULL or EXTRAVIEW:
        for k, drop in RESTR.items():
            fr = [c for c in feats if c not in drop]
            M[f"survformer_restricted_{k}"] = Ens(Xtr[fr].to_numpy(float), ttr, etr, fr, {c: groups[c] for c in fr})
    v = stage_views(feats, mri)
    M["cox_stage"] = {k: CoxStage(Xtr, ttr, etr, [c for c in feats if c in v[k]]) for k in v}
    if EXTRAVIEW:
        return {k: x for k, x in M.items() if k in ("survformer", "cox_stage") or k.startswith("survformer_restricted_")}
    M["cox_unified"] = CoxStage(Xtr, ttr, etr, feats)
    log(f"    models fitted in {time.time() - t1:.0f}s")
    return M


rows = []
strat = XA.BL_DX.astype(int) * 2 + XA.EVENT.astype(int)
METAA = ["RID", "BL_DX", "PHASE", "T_YEARS", "EVENT"]
for rep in range(R):
    log(f"\n=== design F, repeat {rep + 1}/{R} ===")
    idx = np.arange(len(XA))
    tr, rest = train_test_split(idx, test_size=0.4, stratify=None if NOSTRAT else strat, random_state=SEED + rep)
    ca, te = train_test_split(rest, test_size=0.5, stratify=None if NOSTRAT else strat.iloc[rest], random_state=SEED + rep)
    ref = pd.Series(False, index=XA.index); ref.iloc[tr] = (XA.BL_DX.iloc[tr] == 1).to_numpy()
    PA = fit_wscore(XA, ref)
    nref = XN.BL_DX == 1
    if HARM == "subset":                                   # NACC reference = random 30% of NACC CN, excluded from evaluation
        rsn = np.random.default_rng(SEED); nref = nref & (rsn.random(len(XN)) < 0.30)
    PN = PA if HARM == "strict" else fit_wscore(XN, nref)
    keep = [c for c in MRAW if c in PA and c in PN and XA[c].iloc[tr].notna().mean() > 0.5 and XN[c].notna().mean() > 0.5]
    DA = design_matrix(XA, PA, keep); DN = design_matrix(XN, PN, keep)
    feats = DEMO + COG + keep + BIO
    groups = {**{c: "demo" for c in DEMO}, **{c: "cog" for c in COG}, **{c: "mri" for c in keep}, **{c: "bio" for c in BIO}}
    M = fit_all(DA.iloc[tr], XA.T_YEARS.to_numpy()[tr], XA.EVENT.to_numpy()[tr], feats, groups, keep)
    v = stage_views(feats, keep)
    MAINV = {k: x for k, x in v.items() if k in ("T0", "T1", "T2", "T2p") or k.startswith("T3")}
    roles = [("train", tr)] if ADDTRAIN else ([("cal", ca), ("test", te)] + ([("train", tr)] if (FULL or V11 or NOSTRAT) else []))
    for role, ii in roles:
        meta = XA.iloc[ii][METAA].rename(columns={"RID": "id"}).reset_index(drop=True)
        meta = meta.assign(has_plasma=XA.plasma_ptau217.iloc[ii].notna().to_numpy(), has_pet=XA.centiloid.iloc[ii].notna().to_numpy(),
                           has_csf=XA.csf_ptau_ab42.iloc[ii].notna().to_numpy())
        Mr = {"survformer": M["survformer"]} if (role == "train" and not V11) else M
        predict(Mr, DA.iloc[ii].reset_index(drop=True), meta, MAINV if role == "train" else v, role, rep, "F", rows)
    if FULL:                                               # cross-fitted (2-fold) training predictions: candidate ordering without in-sample optimism
        f1, f2 = train_test_split(tr, test_size=0.5, stratify=strat.iloc[tr], random_state=SEED + 100 + rep)
        for fit_i, prd_i in [(f1, f2), (f2, f1)]:
            Mcf = Ens(DA.iloc[fit_i][feats].to_numpy(float), XA.T_YEARS.to_numpy()[fit_i], XA.EVENT.to_numpy()[fit_i], feats, groups)
            meta = XA.iloc[prd_i][METAA].rename(columns={"RID": "id"}).reset_index(drop=True)
            meta = meta.assign(has_plasma=XA.plasma_ptau217.iloc[prd_i].notna().to_numpy(), has_pet=XA.centiloid.iloc[prd_i].notna().to_numpy(),
                               has_csf=XA.csf_ptau_ab42.iloc[prd_i].notna().to_numpy())
            predict({"survformer": Mcf}, DA.iloc[prd_i].reset_index(drop=True), meta, MAINV, "train_cf", rep, "F", rows)
    metaN = XN[["NACCID", "BL_DX", "T_YEARS", "EVENT", "EVENT_AD", "DEATH_BEFORE_DEM", "T_DEATH_YEARS"]].rename(columns={"NACCID": "id"})
    if not ADDTRAIN and not V11:
        ev = ~nref.to_numpy() if HARM == "subset" else np.ones(len(XN), bool)
        predict(M, DN[ev].reset_index(drop=True), metaN[ev].reset_index(drop=True), v, "nacc", rep, "E", rows, ext=True)
    pd.concat(rows).to_csv(PROC / f"v5_predictions{OTAG}_partial.csv", index=False)
    log(f"  repeat {rep + 1} done ({time.time() - T0_:.0f}s); MRI features {len(keep)}; train {len(tr)}, cal {len(ca)}, test {len(te)}")

if V11:                                                   # merge: keep every existing row, add only new (role, model, stage) rows
    old = pd.read_csv(PROC / f"v5_predictions{TAG}.csv", low_memory=False); new = pd.concat(rows)
    key = ["design", "rep", "role", "model", "stage"]
    have = set(map(tuple, old[key].drop_duplicates().astype(str).to_numpy()))
    new = new[[tuple(x) not in have for x in new[key].astype(str).to_numpy()]]
    P = pd.concat([old, new], ignore_index=True); P.to_csv(PROC / f"v5_predictions{TAG}.csv", index=False)
    (PROC / f"v5_predictions{OTAG}_partial.csv").unlink(missing_ok=True)
    log(f"EXPERIMENT 96b (v11) COMPLETED in {time.time() - T0_:.0f} s; added {len(new)} rows: "
        f"{new.groupby(['role', 'model']).stage.unique().to_dict()}"); sys.exit(0)
if HARM or NOSTRAT:
    P = pd.concat(rows); P.to_csv(PROC / f"v5_predictions{OTAG}.csv", index=False)
    (PROC / f"v5_predictions{OTAG}_partial.csv").unlink(missing_ok=True)
    log(f"EXPERIMENT 96b ({HARM or 'nostrat'}) COMPLETED in {time.time() - T0_:.0f} s"); sys.exit(0)
log("\n=== design T: ADNI1 + GO/2 -> ADNI3 ===")
dev = np.where(XA.PHASE.isin(["ADNI1", "ADNIGO2"]))[0]; tst = np.where(XA.PHASE == "ADNI3")[0]
tr, ca = train_test_split(dev, test_size=0.2, stratify=strat.iloc[dev], random_state=SEED)
ref = pd.Series(False, index=XA.index); ref.iloc[tr] = (XA.BL_DX.iloc[tr] == 1).to_numpy()
PA = fit_wscore(XA, ref); PN = fit_wscore(XN, XN.BL_DX == 1)
keep = [c for c in MRAW if c in PA and c in PN and XA[c].iloc[tr].notna().mean() > 0.5 and XN[c].notna().mean() > 0.5]
DA = design_matrix(XA, PA, keep); feats = DEMO + COG + keep + BIO
groups = {**{c: "demo" for c in DEMO}, **{c: "cog" for c in COG}, **{c: "mri" for c in keep}, **{c: "bio" for c in BIO}}
ABL, ABLATE = ABLATE, False
M = fit_all(DA.iloc[tr], XA.T_YEARS.to_numpy()[tr], XA.EVENT.to_numpy()[tr], feats, groups, keep); ABLATE = ABL
v = stage_views(feats, keep)
for role, ii in ([("train", tr)] if ADDTRAIN else [("cal", ca), ("adni3", tst)]):
    meta = XA.iloc[ii][METAA].rename(columns={"RID": "id"}).reset_index(drop=True)
    meta = meta.assign(has_plasma=XA.plasma_ptau217.iloc[ii].notna().to_numpy(), has_pet=XA.centiloid.iloc[ii].notna().to_numpy(),
                       has_csf=XA.csf_ptau_ab42.iloc[ii].notna().to_numpy())
    predict(M, DA.iloc[ii].reset_index(drop=True), meta, v, role, 0, "T", rows)
log(f"  temporal: train {len(tr)}, cal {len(ca)}, ADNI3 {len(tst)}; overlap of ids: {len(set(XA.RID.iloc[dev]) & set(XA.RID.iloc[tst]))}")

P = pd.concat(rows)
if COXONLY or ADDTRAIN or EXTRAVIEW:
    old = pd.read_csv(PROC / f"v5_predictions{TAG}.csv", low_memory=False)
    if EXTRAVIEW:
        old = old[~old.stage.str.endswith("_cogonly")]
    old = old[~old.model.isin(["cox_stage", "cox_unified"])] if COXONLY else (old[old.role != "train"] if ADDTRAIN else old)
    log(f"  replacing Cox rows: kept {len(old)} rows of other models, new Cox rows {len(P)}")
    P = pd.concat([old, P], ignore_index=True)
P.to_csv(PROC / f"v5_predictions{TAG}.csv", index=False)
(PROC / f"v5_predictions{OTAG}_partial.csv").unlink(missing_ok=True)
pd.DataFrame(dict(n_rows=[len(P)], models=[",".join(sorted(P.model.unique()))], R=[R])).to_csv(OUT / "run_info.csv", index=False)
A_manifest = dict(script="96b", argv=" ".join(sys.argv[1:]), seed=SEED, ensemble_seeds=SEEDS, epochs=EPOCHS, R=R, full=FULL,
                  landmark_sha256_adni=hashlib.sha256((PROC / f"v5_adni_landmark{TAG}.csv").read_bytes()).hexdigest(),
                  landmark_sha256_nacc=hashlib.sha256((PROC / f"v5_nacc_landmark{TAG}.csv").read_bytes()).hexdigest(),
                  python=platform.python_version(), torch=torch.__version__, sklearn=sklearn.__version__, sksurv=sksurv.__version__,
                  numpy=np.__version__, pandas=pd.__version__, roles=",".join(sorted(P.role.unique())))
pd.DataFrame([A_manifest]).to_csv(OUT / "run_manifest.csv", index=False)
log(f"\nEXPERIMENT 96b COMPLETED in {time.time() - T0_:.0f} s; predictions {len(P)} rows (local); saved {OUT}")
