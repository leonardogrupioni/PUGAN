"""Additional analyses reported in the paper. Run after tools/backbones.py.

    python tools/checks.py

  clip_transfer.csv          transfer of the CLIP probe and of the CNN detectors between arms
  content_match.csv          similarity between each synthetic image and its photo
  file_signal_by_slice.csv   file size and sharpness on the Stanford and Amora photos
  image_effect_by_judge.csv  effect of the prompt on Gemini images for each group of detectors
  exposure_no_amora.csv      exposure test with heads trained without the Amora photos

The tables are written to pugan/results."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import backbones as B

ROOT, RESULTS, CACHE, ARMS = B.ROOT, B.RESULTS, B.CACHE, B.ARMS
N_BOOT = 1000
man = pd.read_csv(RESULTS / "manifest.csv")
real = man[man.arm == "real"].sort_values("key")
KEYS, FOLD, AMORA = real.key.values, real.fold.values, real.origin.values == "amora"
N = len(KEYS)
FOLDS = [np.where(FOLD == k)[0] for k in range(5)]
ST = [g[~AMORA[g]] for g in FOLDS]
AM = [g[AMORA[g]] for g in FOLDS]


def save(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / name, index=False)
    print(f"\n{name}\n{d.round(4).to_string(index=False)}", flush=True)
    return d


def embeddings():
    z = np.load(RESULTS / "clip_embeddings.npz")
    at = {"/".join(p.split("/")[-3:]): e for p, e in zip(z["paths"], z["emb"])}
    return {a: np.stack([at[f"normalized_v2/{a}/{k}.jpg"] for k in KEYS]) for a in ["real"] + ARMS}


def held_out_probs(X_real, X_fake, X_test):
    """Probability of synthetic for each row of each test matrix, from the fold that left it out."""
    out = [np.empty(N) for _ in X_test]
    for k in range(5):
        tr, te = FOLD != k, FOLD == k
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        clf.fit(np.r_[X_real[tr], X_fake[tr]], np.r_[np.zeros(tr.sum()), np.ones(tr.sum())])
        for o, X in zip(out, X_test):
            o[te] = clf.predict_proba(X[te])[:, 1]
    return out


def clip_transfer(E):
    oof = pd.read_csv(RESULTS / "oof_predictions.csv")
    rows = []
    for a in ARMS:
        p = held_out_probs(E["real"], E[a], [E["real"]] + [E[b] for b in ARMS])
        for j, b in enumerate(ARMS):
            for k, g in enumerate(FOLDS):
                r, f = p[0][g], p[j + 1][g]
                rows.append(("CLIP", a, b, k, B.auc(r, f), ((r <= .5).mean() + (f > .5).mean()) / 2, (f > .5).mean()))
    for (a, b, k), d in oof.groupby(["train_arm", "test_arm", "fold"]):
        r, f = d[d.label == 0].prob.values, d[d.label == 1].prob.values
        rows.append(("CNN", a, b, k, B.auc(r, f), ((r <= .5).mean() + (f > .5).mean()) / 2, (f > .5).mean()))
    d = pd.DataFrame(rows, columns=["detector", "train_arm", "test_arm", "fold", "auc", "acc", "recall"])
    d.to_csv(RESULTS / "clip_transfer_folds.csv", index=False)
    save(d.groupby(["detector", "train_arm", "test_arm"], as_index=False)[["auc", "acc", "recall"]].mean(), "clip_transfer.csv")
    gen = lambda s: s.str.split("_").str[0]
    d["pair"] = np.where(d.train_arm == d.test_arm, "same arm",
                         np.where(gen(d.train_arm) == gen(d.test_arm), "other prompt", "other generator"))
    f = d.groupby(["detector", "pair", "fold"])[["auc", "acc"]].mean()
    print(f.groupby(["detector", "pair"]).agg(["mean", "std"]).round(4))
    w = f.auc.unstack("pair")
    for c in ("other prompt", "other generator"):
        x = (w["same arm"] - w[c]).groupby("detector").agg(["mean", "std"])
        print("AUC drop,", c, x.round(4).to_dict("index"))


def content_match(E):
    rows = []
    for a in ARMS:
        s = E[a] @ E["real"].T
        own = np.diag(s)
        other = [s[i][(AMORA == AMORA[i]) & (np.arange(N) != i)].mean() for i in range(N)]
        rank = (s > own[:, None]).sum(1) + 1
        rows.append({"arm": a, "own_photo": own.mean(), "other_photos_same_slice": np.mean(other),
                     "closer_to_own": (own > other).mean(), "top1": (rank <= 1).mean(), "top5": (rank <= 5).mean(),
                     "median_rank": np.median(rank)})
    save(rows, "content_match.csv")
    s = np.triu(E["real"] @ E["real"].T, 1)
    i, j = np.where(s > 0.95)
    print("photo pairs above 0.95 similarity:", len(i), "| across folds:", (FOLD[i] != FOLD[j]).sum(),
          "| of those in Amora:", ((FOLD[i] != FOLD[j]) & AMORA[i] & AMORA[j]).sum())


def file_signal():
    def look(path):
        g = np.asarray(Image.open(path).convert("L"))
        lap = cv2.Laplacian(g, cv2.CV_64F)
        h, w = g.shape
        c = np.zeros(g.shape, bool)
        c[h // 4:h - h // 4, w // 4:w - w // 4] = True
        size = path.stat().st_size
        return size, size / g.size, np.log((lap[~c].var() + 1) / (lap[c].var() + 1)), np.log1p(lap.var())
    Q = {a: np.array([look(ROOT / f"pugan/normalized_v2/{a}/{k}.jpg") for k in KEYS]) for a in ["real"] + ARMS}
    rng, rows = np.random.default_rng(B.SEED), []
    for a in ARMS:
        r, f = held_out_probs(Q["real"][:, :2], Q[a][:, :2], [Q["real"][:, :2], Q[a][:, :2]])
        size = np.log(Q[a][:, 0] / Q["real"][:, 0])
        edge, sharp = (Q[a][:, c] - Q["real"][:, c] for c in (2, 3))
        for name, g in (("stanford", np.where(~AMORA)[0]), ("amora", np.where(AMORA)[0])):
            boot = [B.auc(r[i], f[i]) for i in (rng.choice(g, len(g)) for _ in range(N_BOOT))]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"arm": a, "slice": name, "file_auc": B.auc(r[g], f[g]), "ci_low": lo, "ci_high": hi,
                         "smaller_file": (size[g] < 0).mean(), "log_size": np.median(size[g]),
                         "size_p": stats.wilcoxon(size[g]).pvalue, "edge_diff": np.median(edge[g]),
                         "edge_p": stats.wilcoxon(edge[g]).pvalue, "sharp_diff": np.median(sharp[g]),
                         "rho_size_sharp": stats.spearmanr(size[g], sharp[g]).statistic,
                         "rho_size_edge": stats.spearmanr(size[g], edge[g]).statistic})
    save(rows, "file_signal_by_slice.csv")


def image_effect():
    rows = []
    for name in ("efficientnet_imagenet", "resnet50_imagenet", "resnet50_places365", "resnet50_clip", "resnet50_random"):
        sc = np.load(CACHE / f"scores_{name}.npy")[-1]

        def effect(judges, seeds, groups):
            return np.mean([B.auc(sc[s, t, 0, g], sc[s, t, 4, g]) - B.auc(sc[s, t, 0, g], sc[s, t, 3, g])
                            for t in judges for s in seeds for g in groups])
        for label, judges in (("trained on G-C", [2]), ("trained on G-CQ", [3]), ("trained on FLUX", [0, 1])):
            rng = np.random.default_rng(B.SEED)
            boot = [effect(judges, [rng.integers(B.SEEDS)], [np.r_[rng.choice(s, len(s)), rng.choice(a, len(a))]
                                                             for s, a in zip(ST, AM)]) for _ in range(N_BOOT)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append((name, label, effect(judges, range(B.SEEDS), FOLDS), lo, hi))
    save([dict(zip(("backbone", "detector", "estimate", "ci_low", "ci_high"), r)) for r in rows], "image_effect_by_judge.csv")


def exposure():
    banks, rows = None, []
    for ep in B.EPOCHS:
        sc = {}
        for name in ("resnet50_imagenet", "resnet50_places365"):
            f = CACHE / f"no_amora_{name}_{ep}.npy"
            if not f.exists():
                banks = banks or torch.load(CACHE / "features.pt")
                bank, out = banks[name].to(B.DEVICE), np.full((B.SEEDS, 4, 5, N), np.nan)
                for arm in range(4):
                    for k in range(5):
                        fold_of = np.where(AMORA, k, FOLD)   # every Amora photo is held out, always
                        out[:, arm][:, :, FOLD == k] = B.train_heads(bank, fold_of, arm, k, ep)[:, :, FOLD == k]
                np.save(f, out)
            sc[name] = np.load(f)

        def gap(s, seeds, groups):
            return np.mean([B.auc(s[x, t, 0, g], s[x, t, t + 1, g]) for t in range(4) for x in seeds[t] for g in groups])
        full = [range(B.SEEDS)] * 4
        level = {(n, w): gap(s, full, g) for n, s in sc.items() for w, g in (("stanford", ST), ("amora", AM))}
        diff = lambda v: v[0] - v[1] - v[2] + v[3]
        rng, boot = np.random.default_rng(B.SEED), []
        for _ in range(N_BOOT):
            st, am = [rng.choice(g, len(g)) for g in ST], [rng.choice(g, len(g)) for g in AM]
            v = []
            for s in sc.values():
                seeds = rng.integers(0, B.SEEDS, (4, 1))
                v += [gap(s, seeds, st), gap(s, seeds, am)]
            boot.append(diff(v))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"epochs": ep, **{f"{n}_{w}": x for (n, w), x in level.items()},
                     "imagenet_minus_places": diff(list(level.values())), "ci_low": lo, "ci_high": hi})
    save(rows, "exposure_no_amora.csv")


if __name__ == "__main__":
    E = embeddings()
    clip_transfer(E)
    content_match(E)
    file_signal()
    image_effect()
    exposure()
