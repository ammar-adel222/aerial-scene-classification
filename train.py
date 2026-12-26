# Run on Kaggle with GPU, Internet and the extracted FCIS dataset attached.
# For a Linux GPU host place the dataset under ./input and run from this folder.
from pathlib import Path

INPUT = Path("/kaggle/input") if Path("/kaggle/input").is_dir() else Path("input")
WORK = (
    Path("/kaggle/working")
    if Path("/kaggle/working").is_dir()
    else Path("training_output")
)
WORK.mkdir(exist_ok=True)
from pathlib import Path
import csv, gc, hashlib, io, json, math, os, random, subprocess, sys, time, zipfile

START = time.monotonic()
QUICK = False
FOLDS = [0, 1, 2, 3, 4]  # Choose a subset to run in separate sessions
BUDGET_HOURS = 9.5  # Stop between jobs. Use None to disable the time guard.
BATCH, WORKERS = 32, 2
SEED = 2026
AUX_WEIGHT = 0.2
KEEP_WEIGHTS = True
VARIANTS = ("global", "efficient", "dino")
EPOCHS = {"global": 12, "ordinal": 12, "efficient": 12, "dino": 24}
assert EPOCHS["global"] == EPOCHS["ordinal"]
assert FOLDS and len(set(FOLDS)) == len(FOLDS) and set(FOLDS) <= set(range(5))
CONV = "timm/convnext_tiny.fb_in22k_ft_in1k@bc48a87f119bae1b06418f5340bfa97ef75d4609"
EFF = "timm/tf_efficientnetv2_s.in21k_ft_in1k@ea9abc143ea2b9d8e1ec1de277bce02149b9cf0e"
DINO = "facebook/dinov2-base"
REV = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
import timm, torch, transformers
import numpy as np
import pandas as pd
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel
from tqdm.auto import tqdm
from IPython.display import display

if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU accelerator in Kaggle.")
DEVICE = torch.device("cuda")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
print(
    torch.cuda.get_device_name(),
    torch.__version__,
    timm.__version__,
    transformers.__version__,
)

MANIFESTS = {
    "labels.csv": "fe184eb4465bb61c2d958f430e7181eeada8cfb43eeecd59cb074fcad2b8806c",
    "test.csv": "d715d4de46776e11fd221a68e4e3f54f240d9a0b008a6bc3239a0be255af3f1b",
    "sample_submission.csv": "a30113c946a52751dfb45f6302446fb7e558e2825412c2b9a60b3391fa5a7f25",
}


def fcis_release(root):
    for manifest in root.rglob("labels.csv"):
        candidate = manifest.parent
        files = {item.name.casefold(): item for item in candidate.iterdir()}
        train = files.get("data", files.get("train"))
        test = files.get("test")
        if train is None or test is None or not train.is_dir() or not test.is_dir():
            continue
        if all(
            name in files
            and files[name].is_file()
            and hashlib.sha256(files[name].read_bytes()).hexdigest() == checksum
            for name, checksum in MANIFESTS.items()
        ):
            return candidate, {"data": train, "test": test}, files
    return None


release = fcis_release(INPUT)
if release is None:
    raise FileNotFoundError(
        "Attach the extracted official FCIS dataset with labels.csv, test.csv, sample_submission.csv, data/ and test/."
    )
DATA_ROOT, FOLDERS, manifest_paths = release
print("Verified FCIS release:", DATA_ROOT)


def read_rows(name):
    with manifest_paths[name].open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


labels = {row["image_id"]: row["label"] for row in read_rows("labels.csv")}
test_ids = [row["image_id"] for row in read_rows("sample_submission.csv")]
assert len(labels) == 11476 and len(set(test_ids)) == len(test_ids) == 1100
assert test_ids == [row["image_id"] for row in read_rows("test.csv")]
CLASSES = sorted(set(labels.values()))
LABEL_INDEX = {name: i for i, name in enumerate(CLASSES)}


assert set(labels).isdisjoint(test_ids)
for folder, ids in [("data", labels), ("test", test_ids)]:
    assert all((FOLDERS[folder] / f"{i}.jpg").is_file() for i in ids)

links = [line.split() for line in """
02e7df89b395 c6a07656c5c9
0d557b618a17 e79f9f3d19ee
0f3f0f4852d6 61e561bbca79
0f3f0f4852d6 d02c75f9198d
1f115b76d92c f1043785658b
2b843ef3d86d 57d9cbb0309e
3e9639ba0ed2 9793b9b41374
3f738f5019a2 9793b9b41374
436e3c49770e 755d814b5f5b
439db29d4bc8 57d9cbb0309e
567e642e052d 61e561bbca79
567e642e052d e79f9f3d19ee
567e642e052d f2f5b1762c41
58c1aad6f3f8 e0827f7611a5
5bc677caabff d220f7040da1
61e561bbca79 f2f5b1762c41
76d70561d2d1 ec7e91c60800
7885187d18fc 90ce82e8e9a5
7af6cd4199a7 f6ff3521c225
8eb225790cdb 92fbacf6d5d1
8ee9581ae061 df162ec3be84
c5285425c7a9 e0827f7611a5
e00bd5343158 e79f9f3d19ee
""".strip().splitlines()]


def grouped_folds(labels, links):
    rng = random.Random(SEED)
    parent = {i: i for i in labels}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in links:
        x, y = root(i), root(j)
        parent[max(x, y)] = min(x, y)
    groups = {}
    for i in sorted(labels):
        groups.setdefault(root(i), []).append(i)
    folds = [[] for _ in range(5)]
    for cl in CLASSES:
        items = [v for v in groups.values() if labels[v[0]] == cl]
        assert all(labels[i] == cl for group in items for i in group)
        rng.shuffle(items)
        counts = [0] * 5
        for members in sorted(items, key=len, reverse=True):
            k = min(range(5), key=lambda j: (counts[j], len(folds[j]), rng.random()))
            folds[k].extend(members)
            counts[k] += len(members)
        assert max(counts) - min(counts) <= 1
    return [sorted(f) for f in folds], {i: root(i) for i in labels}


folds, group = grouped_folds(labels, links)
assert sorted(sum(folds, [])) == sorted(labels)
fold_of = {i: k for k, ids in enumerate(folds) for i in ids}
assert all(fold_of[a] == fold_of[b] for a, b in links)
if QUICK:
    folds = [
        [i for cl in CLASSES for i in [j for j in fold if labels[j] == cl][:3]]
        for fold in folds
    ]
all_ids = sorted(sum(folds, []))
test_run = test_ids[:24] if QUICK else test_ids
manifest = pd.DataFrame(
    [(i, labels[i], fold_of[i], group[i]) for i in all_ids],
    columns=["image_id", "label", "fold", "group"],
)
display(pd.crosstab(manifest.label, manifest.fold, margins=True))


def targets(ids):
    return np.asarray([LABEL_INDEX[labels[i]] for i in ids], dtype=np.int64)


RES = [LABEL_INDEX[c + "_residential"] for c in ("sparse", "medium", "dense")]
level = np.full(len(CLASSES), -1, dtype=np.int64)
level[RES] = [0, 1, 2]
recipe = dict(
    version="exp10-v1",
    quick=QUICK,
    classes=CLASSES,
    seed=SEED,
    epochs=EPOCHS,
    batch=BATCH,
    aux=AUX_WEIGHT,
    backbones=[CONV, EFF, DINO, REV],
    manifests=MANIFESTS,
    split=hashlib.sha256(
        manifest.to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest(),
)
tag = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
OUT = WORK / ("exp10-" + tag)
OUT.mkdir(exist_ok=True)
manifest.to_csv(OUT / "folds.csv", index=False)
(OUT / "recipe.json").write_text(json.dumps(recipe, indent=2))
print(tag, len(all_ids), "labeled images", len(test_run), "test images")


class Tiles(Dataset):
    def __init__(self, ids, folder):
        self.ids, self.folder = ids, FOLDERS[folder]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        with Image.open(self.folder / f"{image_id}.jpg") as tile:
            image = np.array(tile.convert("RGB"))
        return image, LABEL_INDEX[labels[image_id]] if image_id in labels else -1


LEVEL = torch.tensor(level, device=DEVICE)


def batches(ids, train=False, folder="data", seed=SEED):
    return DataLoader(
        Tiles(ids, folder),
        batch_size=BATCH,
        shuffle=train,
        generator=torch.Generator().manual_seed(seed),
        num_workers=WORKERS,
        pin_memory=True,
        persistent_workers=train and WORKERS > 0,
    )


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pixels(batch):
    return batch.to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255


class SceneCNN(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.base = timm.create_model(
            "hf-hub:" + (EFF if name == "efficient" else CONV),
            pretrained=True,
            num_classes=0,
        )
        cfg = timm.data.resolve_model_data_config(self.base)
        for key in ("mean", "std"):
            self.register_buffer(key, torch.tensor(cfg[key])[None, :, None, None])
        d = self.base.num_features
        self.classifier = nn.Linear(d, len(CLASSES))
        self.ordinal = name == "ordinal"
        if self.ordinal:
            self.density = nn.Linear(d, 1)
            self.raw_gap = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        pooled = self.base(
            ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        )
        aux = None
        if self.ordinal:
            score = self.density(pooled).float()
            aux = torch.cat((score, score - F.softplus(self.raw_gap)), dim=1)
        return self.classifier(pooled), aux


def objective(logits, aux, y):
    ce = F.cross_entropy(logits.float(), y, label_smoothing=0.05)
    if aux is None:
        return ce
    ranks = LEVEL[y]
    targets = torch.stack([ranks >= 1, ranks >= 2], dim=1).float()
    losses = F.binary_cross_entropy_with_logits(aux, targets, reduction="none").mean(1)
    mask = (ranks >= 0).float()
    return ce + AUX_WEIGHT * (losses * mask).sum() / mask.sum().clamp_min(1)


@torch.inference_mode()
def cnn_predict(model, ids, folder):
    model.eval()
    parts = []
    for batch, _ in batches(ids, folder=folder):
        x = pixels(batch)
        with torch.autocast("cuda", dtype=torch.float16):
            views = [model(torch.rot90(x, k, (-2, -1)))[0] for k in range(4)]
        parts.append(torch.stack(views).float().softmax(-1).mean(0).cpu().numpy())
    return np.concatenate(parts)


def train_cnn(name, k, train_ids, valid_ids):
    seed = SEED + k
    seed_all(seed)
    model = SceneCNN(name).to(DEVICE, memory_format=torch.channels_last)
    seed_all(seed)
    aug = random.Random(seed)
    loader = batches(train_ids, train=True, seed=seed)
    trunk = list(model.base.parameters())
    head = [v for key, v in model.named_parameters() if not key.startswith("base.")]
    opt = torch.optim.AdamW(
        [dict(params=trunk, lr=1e-4), dict(params=head, lr=3e-4)], weight_decay=0.02
    )
    scaler = torch.amp.GradScaler("cuda")
    epochs = 1 if QUICK else EPOCHS[name]
    history = []
    for ep in range(epochs):
        model.train()
        total = torch.zeros((), device=DEVICE)
        for step, (batch, y) in enumerate(loader, 1):
            x = torch.rot90(pixels(batch), aug.randrange(4), (-2, -1))
            if aug.random() < 0.5:
                x = x.flip(-1)
            y = y.to(DEVICE, non_blocking=True)
            progress = ep + step / len(loader)
            factor = (
                progress
                if progress <= 1
                else 0.1
                + 0.45 * (1 + math.cos(math.pi * (progress - 1) / max(1, epochs - 1)))
            )
            for pg, rate in zip(opt.param_groups, [1e-4, 3e-4]):
                pg["lr"] = rate * factor
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits, aux = model(x)
                loss = objective(logits, aux, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.detach() * len(y)
        history.append(total.item() / len(train_ids))
        if not math.isfinite(history[-1]):
            raise ValueError("Nonfinite CNN loss")
        print(
            f"Fold {k} {name} {ep+1}/{epochs} training loss {history[-1]:.4f}",
            flush=True,
        )
    del loader, opt, scaler
    return (
        model,
        cnn_predict(model, valid_ids, "data"),
        cnn_predict(model, test_run, "test"),
        history,
    )


DINO_FEATURES = None


@torch.no_grad()
def encode_dino():
    encoder = (
        AutoModel.from_pretrained(
            DINO,
            revision=REV,
            use_kernels=False,
            use_safetensors=True,
            attn_implementation="sdpa",
        )
        .eval()
        .to(DEVICE)
    )
    encoder.requires_grad_(False)
    encoder.save_pretrained(WORK / "dinov2", safe_serialization=True)
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE)[None, :, None, None]
    result = torch.empty(len(all_ids) + len(test_run), 4, 1536, dtype=torch.float16)
    pos = 0
    for ids, folder in [(all_ids, "data"), (test_run, "test")]:
        for batch, _ in tqdm(batches(ids, folder=folder), desc="Frozen DINO " + folder):
            x = F.interpolate(
                pixels(batch),
                size=(252, 252),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            x = (x - mean) / std
            for view in range(4):
                with torch.autocast("cuda", dtype=torch.float16):
                    h = encoder(
                        pixel_values=torch.rot90(x, view, (-2, -1)).contiguous()
                    ).last_hidden_state
                feat = torch.cat(
                    [
                        F.layer_norm(h[:, 0].float(), (768,)),
                        F.layer_norm(h[:, 1:].float().mean(1), (768,)),
                    ],
                    1,
                )
                result[pos : pos + len(x), view].copy_(feat)
            pos += len(x)
    assert pos == len(result)
    return result


def train_dino(k, train_ids, valid_ids):
    global DINO_FEATURES
    if DINO_FEATURES is None:
        DINO_FEATURES = encode_dino()
        torch.cuda.empty_cache()
    idx = {i: j for j, i in enumerate(all_ids + test_run)}

    def indices(ids):
        return torch.tensor([idx[i] for i in ids], dtype=torch.long)

    seed_all(SEED + k)
    head = nn.Sequential(
        nn.Linear(1536, 1024), nn.GELU(), nn.Dropout(0.2), nn.Linear(1024, len(CLASSES))
    ).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.02)
    epochs = 1 if QUICK else EPOCHS["dino"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=3e-5
    )
    rows = indices(train_ids)
    y = torch.tensor(targets(train_ids), device=DEVICE)
    history = []
    for ep in range(epochs):
        head.train()
        total = torch.zeros((), device=DEVICE)
        for j in torch.randperm(len(rows)).split(128):
            x = DINO_FEATURES[rows[j], torch.randint(4, (len(j),))].to(
                DEVICE, dtype=torch.float32
            )
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(x), y[j.to(DEVICE)], label_smoothing=0.05)
            loss.backward()
            opt.step()
            total += loss.detach() * len(j)
        scheduler.step()
        history.append(total.item() / len(rows))
        if not math.isfinite(history[-1]):
            raise ValueError("Nonfinite DINO loss")

    @torch.no_grad()
    def predict(ids):
        head.eval()
        return torch.cat(
            [
                head(DINO_FEATURES[j].to(DEVICE, dtype=torch.float32))
                .softmax(-1)
                .mean(1)
                .cpu()
                for j in indices(ids).split(128)
            ]
        ).numpy()

    return head, predict(valid_ids), predict(test_run), history


def check_probs(p, ids):
    assert p.shape == (len(ids), len(CLASSES))
    assert (
        np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-5)
    )


def file_name(k, m):
    return f"exp10_{tag}_fold{k}_{m}.npz"


def read_job(file, k, m):
    with np.load(file, allow_pickle=False) as d:
        assert str(d["tag"]) == tag and int(d["fold"]) == k and str(d["model"]) == m
        assert (
            d["classes"].tolist() == CLASSES
            and d["valid_ids"].tolist() == folds[k]
            and d["test_ids"].tolist() == test_run
        )
        valid, test = d["valid"], d["test"]
        check_probs(valid, folds[k])
        check_probs(test, test_run)
        return valid, test


jobs = [(k, m) for k in range(5) for m in VARIANTS]
lookup = {file_name(k, m): (k, m) for k, m in jobs}


def restore_files():
    # Only resume from complete prediction/weight pairs in an attached export.
    import shutil

    for k, m in jobs:
        name = file_name(k, m)
        w = f"fold{k}_{m}.pt"
        for path in INPUT.rglob(name):
            source = path.parent / w
            if not source.is_file() or path.parent.name != OUT.name:
                continue
            if (OUT / name).exists() and (OUT / w).exists():
                break
            read_job(path, k, m)
            shutil.copy2(source, OUT / w)
            shutil.copy2(path, OUT / name)
            break


def missing():
    return [
        (k, m)
        for k, m in jobs
        if not (
            (OUT / file_name(k, m)).is_file() and (OUT / f"fold{k}_{m}.pt").is_file()
        )
    ]


def package():
    status = dict(
        missing=missing(), finished=len(jobs) - len(missing()), quick=QUICK, tag=tag
    )
    (OUT / "status.json").write_text(json.dumps(status, indent=2))
    report = WORK / ("exp10-quick-results.zip" if QUICK else "exp10-results.zip")
    with zipfile.ZipFile(
        report.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for f in sorted(OUT.iterdir()):
            if f.suffix in {".npz", ".csv", ".json", ".jpg"}:
                z.write(f, f.name)
    report.with_suffix(".tmp").replace(report)
    return report


def run_job(k, m):
    valid_ids = folds[k]
    train_ids = [i for i in all_ids if fold_of[i] != k]
    assert set(group[i] for i in train_ids).isdisjoint(group[i] for i in valid_ids)
    assert len(train_ids) + len(valid_ids) == len(all_ids)
    print(
        "Starting",
        k,
        m,
        len(train_ids),
        "train",
        len(valid_ids),
        "held out",
        flush=True,
    )
    model, v, t, h = (
        train_dino(k, train_ids, valid_ids)
        if m == "dino"
        else train_cnn(m, k, train_ids, valid_ids)
    )
    check_probs(v, valid_ids)
    check_probs(t, test_run)
    if KEEP_WEIGHTS and not QUICK:
        torch.save(model.state_dict(), OUT / f"fold{k}_{m}.pt")
    dest = OUT / file_name(k, m)
    with dest.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(
            stream,
            tag=tag,
            fold=k,
            model=m,
            classes=CLASSES,
            valid_ids=valid_ids,
            valid=v,
            test_ids=test_run,
            test=t,
            loss=h,
        )
    dest.with_suffix(".tmp").replace(dest)
    print(
        m,
        "fold",
        k,
        "errors",
        int((v.argmax(1) != targets(valid_ids)).sum()),
        flush=True,
    )


restore_files()
print("Remaining jobs", missing())
timings = {}
for k, m in list(missing()):
    if k not in FOLDS:
        continue
    elapsed = time.monotonic() - START
    allowance = timings.get(
        m, 1800 if m != "dino" else (1200 if DINO_FEATURES is None else 90)
    )
    if (
        BUDGET_HOURS is not None
        and not QUICK
        and elapsed + 1.3 * allowance + 180 > BUDGET_HOURS * 3600
    ):
        print("Time guard reached. Resume with this notebook output attached.")
        break
    tick = time.monotonic()
    run_job(k, m)
    gc.collect()
    torch.cuda.empty_cache()
    timings[m] = max(timings.get(m, 0), time.monotonic() - tick)
    print("Saved", package(), "|", len(missing()), "remaining", flush=True)
print("Unfinished jobs:", missing())


blends = {}


def collect():
    oof = {}
    test = {}
    for name in VARIANTS:
        held = {}
        test_parts = []
        for k in range(5):
            v, t = read_job(OUT / file_name(k, name), k, name)
            assert not set(held).intersection(folds[k])
            held.update(zip(folds[k], v))
            test_parts.append(t)
        assert sorted(held) == all_ids
        oof[name] = np.stack([held[i] for i in all_ids])
        test[name] = np.mean(test_parts, axis=0)
    for source, ids in [(oof, all_ids), (test, test_run)]:
        for key, weights in blends.items():
            assert math.isclose(sum(weights.values()), 1)
            source[key] = sum(w * source[m] for m, w in weights.items())
        for p in source.values():
            check_probs(p, ids)
    return oof, test


if missing():
    print("Resume using", package())
    raise RuntimeError(
        "Incomplete folds. Save the full working directory and attach the extracted output to resume. The compact ZIP has no weights."
    )
assert not QUICK, "Full folds are required to export the final submission"
oof, test = collect()
if DINO_FEATURES is None:
    DINO_FEATURES = encode_dino()
features = F.normalize(
    F.normalize(DINO_FEATURES.float(), dim=-1).mean(1), dim=1
).numpy()
cached = WORK / "exp24_inputs.npz"
np.savez_compressed(
    cached,
    ids=all_ids + test_run,
    features=features,
    classes=CLASSES,
    y=targets(all_ids),
    fold=manifest.fold.to_numpy(),
    groups=manifest.group.to_numpy(dtype=str),
    **{
        key: np.vstack([oof[m], test[m]])
        for m, key in [
            ("global", "convnext"),
            ("efficient", "efficientnet"),
            ("dino", "dino"),
        ]
    },
)
print("Reusable features and probabilities saved to", cached)

assert len(list(OUT.glob("fold*_*.pt"))) == 15
assert list((WORK / "dinov2").glob("*.safetensors"))
(WORK / "versions.txt").write_text(
    f'torch=={torch.__version__.split("+")[0]}\ntimm=={timm.__version__}\ntransformers=={transformers.__version__}\nnumpy\npillow\nsafetensors\n'
)
from reproduce import reproduce

reproduce(cached, WORK, verify=False)

with zipfile.ZipFile(
    WORK / "live_weights.zip", "w", compression=zipfile.ZIP_STORED, allowZip64=True
) as archive:
    for path in [
        *OUT.iterdir(),
        *(WORK / "dinov2").iterdir(),
        cached,
        WORK / "versions.txt",
        WORK / "submission.csv",
    ]:
        if path.is_file():
            archive.write(path, path.relative_to(WORK))
print("Download live_weights.zip for offline inference.")
