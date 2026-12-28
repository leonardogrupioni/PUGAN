"""Evaluate two published detectors with their original weights.

    python tools/published.py FC_WEIGHTS BLUR_JPG_0.1 BLUR_JPG_0.5

Ojha et al. (2023), file fc_weights.pth
    https://github.com/WisconsinAIVision/UniversalFakeDetect
Wang et al. (2020), files blur_jpg_prob0.1.pth and blur_jpg_prob0.5.pth
    https://github.com/PeterWang512/CNNDetection

The preprocessing is the one used by the authors, a central crop of 224 pixels for the first and the
whole image for the second. Images are scored as raw files and after normalisation, so the original
photos and the raw synthetic images are needed in pugan/real_images and pugan/fakes_raw. The results
are written to published_scores.csv and published_detectors.csv in pugan/results."""
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models, transforms

import backbones as B

ROOT, ARMS = B.ROOT, B.ARMS
N_BOOT = 2000


def detectors(fc, p01, p05):
    import open_clip
    clip = open_clip.create_model("ViT-L-14", pretrained="openai").float()
    head = torch.nn.Linear(768, 1)
    head.load_state_dict(torch.load(fc, map_location="cpu", weights_only=True))
    crop = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(*B.CLIP)])
    full = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*B.IMAGENET)])
    clip, head = clip.eval().to(B.DEVICE), head.to(B.DEVICE)
    out = {"ojha2023": (crop, lambda x: head(clip.encode_image(x)))}
    for name, path in (("wang2020_p0.1", p01), ("wang2020_p0.5", p05)):
        net = models.resnet50(weights=None, num_classes=1)
        net.load_state_dict(torch.load(path, map_location="cpu", pickle_module=B.restricted_pickle(),
                                       weights_only=False)["model"])
        out[name] = (full, net.eval().to(B.DEVICE))
    return out


@torch.no_grad()
def score(nets, paths, batch):
    rows = {n: [] for n in nets}
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        for n, (tf, net) in nets.items():
            rows[n].append(net(torch.stack([tf(im) for im in imgs]).to(B.DEVICE)).flatten().cpu())
    return {n: torch.cat(v).numpy() for n, v in rows.items()}


def main():
    man = pd.read_csv(B.RESULTS / "manifest.csv")
    real = man[man.arm == "real"].sort_values("key")
    keys, amora = real.key.values, real.origin.values == "amora"
    originals = {p.stem: p for p in (ROOT / "pugan/real_images").iterdir()}
    where = {"normalised": lambda a, k: ROOT / f"pugan/normalized_v2/{a}/{k}.jpg",
             "raw": lambda a, k: originals[k] if a == "real" else ROOT / f"pugan/fakes_raw/{a}/{k}.png"}
    nets, S, long = detectors(*sys.argv[1:4]), {}, []
    for stage, at in where.items():
        for a in ["real"] + ARMS:
            for n, z in score(nets, [at(a, k) for k in keys], 20 if stage == "normalised" else 1).items():
                S[stage, n, a] = z
                long.append(pd.DataFrame({"stage": stage, "detector": n, "arm": a, "key": keys, "logit": z}))
        print(stage, "scored", flush=True)
    pd.concat(long).to_csv(B.RESULTS / "published_scores.csv", index=False)

    rng, rows = np.random.default_rng(B.SEED), []
    strata = [np.where(~amora)[0], np.where(amora)[0]]
    draws = [np.concatenate([rng.choice(g, len(g)) for g in strata]) for _ in range(N_BOOT)]
    ci = lambda f: np.percentile([f(i) for i in draws], [2.5, 97.5])
    everyone = np.arange(len(keys))
    for stage in where:
        for n in nets:
            r = S[stage, n, "real"]
            f = lambda a: lambda i: B.auc(r[i], S[stage, n, a][i])
            for a in ARMS:
                rows.append((stage, n, a, f(a)(everyone), *ci(f(a)), (S[stage, n, a] > 0).mean(), (r > 0).mean()))
            for g in ("flux", "gemini"):
                d = lambda i, g=g: f(f"{g}_ctxq")(i) - f(f"{g}_ctx")(i)
                rows.append((stage, n, f"{g}: C to CQ", d(everyone), *ci(d), np.nan, np.nan))
    res = pd.DataFrame(rows, columns=["stage", "detector", "arm", "auc", "ci_low", "ci_high", "recall", "false_alarm"])
    res.to_csv(B.RESULTS / "published_detectors.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
