"""Train linear heads on five frozen backbones and compare them on the same images.

    python tools/backbones.py PLACES365_CHECKPOINT

Four backbones belong to the ResNet-50 family and have weights from ImageNet, Places365, CLIP or
random initialisation. The fifth is the EfficientNetV2-S of the main experiment. The Stanford Dogs
photos are part of ImageNet and not of Places365, so comparing these two shows whether having seen
the photos during pretraining helps the detector.

Settings, defined before the results were examined
  - features are standardised with the training photos of each fold
  - heads are trained for 12 and 360 epochs with ten seeds
  - exposure is the AUC on Stanford photos minus the AUC on Amora photos, averaged over the arms

The checkpoint is available at
http://places2.csail.mit.edu/models_places365/resnet50_places365.pth.tar (CC BY).
Features and scores are kept in build/backbones, and the tables go to pugan/results/backbones_*.csv."""
import hashlib
import json
import pickle
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
RESULTS, CACHE = ROOT / "pugan/results", ROOT / "build/backbones"
ARMS = ["flux_ctx", "flux_ctxq", "gemini_ctx", "gemini_ctxq"]
VIEWS, SEEDS, EPOCHS, BATCH, N_BOOT, SEED = 24, 10, [12, 360], 32, 1000, 42
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIP = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
TRAIN_TF = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
                               transforms.RandomHorizontalFlip(), transforms.ToTensor()])
EVAL_TF = transforms.Compose([transforms.Resize(255), transforms.CenterCrop(224), transforms.ToTensor()])


def stable_seed(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class Images(Dataset):
    """Every view of every image, in order. The crop depends only on the view and the image."""
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths) * (VIEWS + 1)

    def __getitem__(self, i):
        view, n = divmod(i, len(self.paths))
        img = Image.open(self.paths[n]).convert("RGB")
        if view == VIEWS:
            return EVAL_TF(img)
        torch.manual_seed(stable_seed("view", SEED, view, n))
        return TRAIN_TF(img)


class TensorsOnly(pickle.Unpickler):
    """Load an old checkpoint accepting only tensors, since a pickle file can execute code."""
    def find_class(self, module, name):
        if (module, name) in {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor"),
                              ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter")} \
                or (module == "torch" and name.endswith("Storage")):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing {module}.{name}")


def restricted_pickle():
    m = types.ModuleType("restricted_pickle")
    m.Unpickler = TensorsOnly
    m.load = lambda f, **kw: TensorsOnly(f, **kw).load()
    return m


def headless(net):
    net.fc = torch.nn.Identity()
    return net


def backbones(places_path):
    places = models.resnet50(weights=None, num_classes=365)
    state = torch.load(places_path, map_location="cpu", pickle_module=restricted_pickle(),
                       weights_only=False, encoding="latin1")["state_dict"]
    places.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    import open_clip
    clip = open_clip.create_model("RN50", pretrained="openai").visual.float()
    torch.manual_seed(SEED)
    blank = models.resnet50(weights=None)
    v2s = models.efficientnet_v2_s(weights="IMAGENET1K_V1")
    v2s.classifier = torch.nn.Identity()
    return {"efficientnet_imagenet": (v2s, IMAGENET),
            "resnet50_imagenet": (headless(models.resnet50(weights="IMAGENET1K_V1")), IMAGENET),
            "resnet50_places365": (headless(places), IMAGENET),
            "resnet50_clip": (clip, CLIP),
            "resnet50_random": (headless(blank), IMAGENET)}


@torch.no_grad()
def extract(paths, places_path):
    nets = {k: (n.eval().to(DEVICE), *(torch.tensor(s, device=DEVICE).view(1, 3, 1, 1) for s in stats))
            for k, (n, stats) in backbones(places_path).items()}
    out = {k: [] for k in nets}
    loader = DataLoader(Images(paths), batch_size=100, num_workers=6)
    t = time.time()
    for i, x in enumerate(loader):
        x = x.to(DEVICE)
        for k, (net, mean, std) in nets.items():
            out[k].append(net((x - mean) / std).flatten(1).half().cpu())
        if i % 50 == 0:
            print(f"batch {i}/{len(loader)}  {time.time() - t:.0f}s", flush=True)
    return {k: torch.cat(v).view(VIEWS + 1, len(paths), -1) for k, v in out.items()}


def train_heads(bank, fold_of, arm, fold, epochs):
    n = len(fold_of)
    tr = np.where(fold_of != fold)[0]
    ids = torch.tensor(np.r_[tr, (arm + 1) * n + tr], device=DEVICE)
    y = torch.tensor([0] * len(tr) + [1] * len(tr), device=DEVICE)
    views = bank[:VIEWS][:, ids].float()
    mu, sd = views.mean((0, 1)), views.std((0, 1)) + 1e-6
    views = (views - mu) / sd
    S, N, D = SEEDS, len(ids), views.shape[-1]
    torch.manual_seed(stable_seed("heads", SEED, ARMS[arm], fold, epochs))
    W = torch.empty(S, D, 2, device=DEVICE).uniform_(-D ** -0.5, D ** -0.5).requires_grad_()
    b = torch.empty(S, 1, 2, device=DEVICE).uniform_(-D ** -0.5, D ** -0.5).requires_grad_()
    opt = torch.optim.AdamW([W, b], lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        order = torch.rand(S, N, device=DEVICE).argsort(1)
        view = torch.randint(0, VIEWS, (S, N), device=DEVICE)
        for s in range(N // BATCH):
            pick = order[:, s * BATCH:(s + 1) * BATCH]
            x = F.dropout(views[view.gather(1, pick), pick], 0.2)
            loss = F.cross_entropy((x @ W + b).flatten(0, 1), y[pick].flatten(), label_smoothing=0.05) * S
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        z = ((bank[VIEWS].float() - mu) / sd) @ W + b
    return (z[..., 1] - z[..., 0]).cpu().numpy().reshape(S, len(ARMS) + 1, n)


def auc(real, fake):
    d = fake[:, None] - real[None]
    return (d > 0).mean() + 0.5 * (d == 0).mean()


def measures(sc, seeds, stanford, amora):
    """sc[seed, train arm, block, photo]. stanford and amora hold one index array per fold."""
    both = [np.r_[a, b] for a, b in zip(stanford, amora)]
    M = np.array([[np.mean([auc(sc[s, t, 0, g], sc[s, t, e + 1, g]) for g in both])
                   for e in range(4)] for t, s in enumerate(seeds)])
    part = [np.mean([auc(sc[s, t, 0, g], sc[s, t, t + 1, g]) for t, s in enumerate(seeds) for g in groups])
            for groups in (stanford, amora)]
    out = {f"auc_{a}": M[i, i] for i, a in enumerate(ARMS)}
    for gen, c, q, judges in (("flux", 0, 1, (2, 3)), ("gemini", 2, 3, (0, 1))):
        out[f"{gen}_in_domain"] = M[q, q] - M[c, c]
        out[f"{gen}_images"] = (M[c, q] - M[c, c] + M[q, q] - M[q, c]) / 2
        out[f"{gen}_detector"] = (M[q, c] - M[c, c] + M[q, q] - M[c, q]) / 2
        out[f"{gen}_images_other_judge"] = np.mean([M[j, q] - M[j, c] for j in judges])
    out["prompt_drop"] = np.mean([M[i, i] for i in range(4)]) - np.mean([M[0, 1], M[1, 0], M[2, 3], M[3, 2]])
    out["generator_drop"] = np.mean(np.diag(M)) - (M[:2, 2:].mean() + M[2:, :2].mean()) / 2
    out.update(auc_stanford=part[0], auc_amora=part[1], stanford_minus_amora=part[0] - part[1])
    return out


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(RESULTS / "manifest.csv")
    real = man[man.arm == "real"].sort_values("key")
    keys, fold_of, origin = real.key.values, real.fold.values, real.origin.values
    paths = [str(ROOT / f"pugan/normalized_v2/{a}/{k}.jpg") for a in ["real"] + ARMS for k in keys]

    bank_file = CACHE / "features.pt"
    if not bank_file.exists():
        torch.save(extract(paths, sys.argv[1]), bank_file)
    banks = torch.load(bank_file)

    scores = {}
    for name, bank in banks.items():
        f = CACHE / f"scores_{name}.npy"
        if not f.exists():
            t, dev = time.time(), bank.to(DEVICE)
            sc = np.full((len(EPOCHS), SEEDS, 4, 5, len(keys)), np.nan, np.float32)
            for e, ep in enumerate(EPOCHS):
                for a in range(4):
                    for k in range(5):
                        held = fold_of == k
                        sc[e, :, a][:, :, held] = train_heads(dev, fold_of, a, k, ep)[:, :, held]
            assert not np.isnan(sc).any()
            np.save(f, sc)
            print(f"{name} heads {time.time() - t:.0f}s", flush=True)
        scores[name] = np.load(f)

    st = [np.where((fold_of == k) & (origin == "stanford"))[0] for k in range(5)]
    am = [np.where((fold_of == k) & (origin == "amora"))[0] for k in range(5)]
    rows, diffs = [], []
    for e, ep in enumerate(EPOCHS):
        point = {n: pd.DataFrame([measures(sc[e], [s] * 4, st, am) for s in range(SEEDS)]).mean()
                 for n, sc in scores.items()}
        # The same resampled photos for every backbone, so that backbones are compared in pairs.
        rng, draws = np.random.default_rng(SEED), {n: [] for n in scores}
        for _ in range(N_BOOT):
            s, a = [rng.choice(g, len(g)) for g in st], [rng.choice(g, len(g)) for g in am]
            for n, sc in scores.items():
                draws[n].append(measures(sc[e], rng.integers(0, SEEDS, 4), s, a))
        draws = {n: pd.DataFrame(d) for n, d in draws.items()}
        for n in scores:
            for m in point[n].index:
                lo, hi = np.percentile(draws[n][m], [2.5, 97.5])
                rows.append((ep, n, m, point[n][m], lo, hi))
        for other in ("resnet50_places365", "resnet50_clip", "resnet50_random"):
            m = "stanford_minus_amora"
            lo, hi = np.percentile(draws["resnet50_imagenet"][m] - draws[other][m], [2.5, 97.5])
            diffs.append((ep, f"resnet50_imagenet minus {other}", point["resnet50_imagenet"][m] - point[other][m], lo, hi))
    res = pd.DataFrame(rows, columns=["epochs", "backbone", "measure", "estimate", "ci_low", "ci_high"])
    exp = pd.DataFrame(diffs, columns=["epochs", "contrast", "estimate", "ci_low", "ci_high"])
    res.to_csv(RESULTS / "backbones_measures.csv", index=False)
    exp.to_csv(RESULTS / "backbones_exposure.csv", index=False)
    json.dump({"views": VIEWS, "seeds": SEEDS, "epochs": EPOCHS, "n_boot": N_BOOT, "seed": SEED,
               "device": DEVICE, "torch": torch.__version__}, open(RESULTS / "backbones_meta.json", "w"), indent=2)
    pd.set_option("display.width", 220)
    for ep in EPOCHS:
        r = res[res.epochs == ep].copy()
        r["v"] = [f"{a:+.3f} [{b:+.3f},{c:+.3f}]" for a, b, c in zip(r.estimate, r.ci_low, r.ci_high)]
        print(f"\n{ep} epochs\n", r.pivot(index="measure", columns="backbone", values="v").to_string())
    print(exp.round(4).to_string())


if __name__ == "__main__":
    main()
