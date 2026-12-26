"""Offline inference for an extracted live_weights.zip and a folder of 256x256 scene images."""

from pathlib import Path
import argparse, csv, os

os.environ["HF_HUB_OFFLINE"] = "1"
from reproduce import retrieve
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument(
        "--neural-only", action="store_true", help="Use the Exp10 base without KNN"
    )
    parser.add_argument(
        "--audit",
        type=Path,
        help="Save model probabilities for comparison with the original cache",
    )
    args = parser.parse_args()
    root = args.weights
    dirs = list(root.glob("exp10-*"))
    dirs = [p for p in dirs if p.is_dir()]
    if len(dirs) != 1 or not list((root / "dinov2").glob("*.safetensors")):
        parser.error(
            "Extract live_weights.zip first. The cached Exp24 solution alone is insufficient."
        )
    models = dirs[0]
    for fold in range(5):
        for family in ["global", "efficient", "dino"]:
            if not (models / f"fold{fold}_{family}.pt").is_file():
                parser.error(f"Missing fold {fold} {family}")
    files = sorted(
        p
        for p in args.images.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    if not files or len({p.stem for p in files}) != len(files):
        parser.error("Supply images with unique filenames.")
    import torch, timm
    from torch import nn
    from torch.nn import functional as F
    from transformers import AutoModel
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(root / "exp24_inputs.npz")
    classes = data["classes"]

    class CNN(nn.Module):
        def __init__(self, name):
            super().__init__()
            arch = "tf_efficientnetv2_s" if name == "efficient" else "convnext_tiny"
            self.base = timm.create_model(arch, pretrained=False, num_classes=0)
            self.classifier = nn.Linear(self.base.num_features, len(classes))
            for key in ["mean", "std"]:
                self.register_buffer(key, torch.zeros(1, 3, 1, 1))

        def forward(self, x):
            return self.classifier(self.base((x - self.mean) / self.std))

    def load(fold, family, model):
        model.load_state_dict(
            torch.load(
                models / f"fold{fold}_{family}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        return model.eval().to(device)

    def batches():
        for i in range(0, len(files), 16):
            arrays = []
            for path in files[i : i + 16]:
                with Image.open(path) as im:
                    if im.size != (256, 256):
                        raise ValueError(f"Expected 256x256 input at {path}")
                    arrays.append(np.array(im.convert("RGB")))
            yield torch.from_numpy(np.stack(arrays)).to(device).float().permute(
                0, 3, 1, 2
            ) / 255

    with torch.inference_mode():
        # Encode the four rotations once for both the MLP and retrieval.
        encoder = (
            AutoModel.from_pretrained(
                root / "dinov2",
                local_files_only=True,
                use_kernels=False,
                attn_implementation="sdpa",
            )
            .eval()
            .to(device)
        )
        chunks = []
        for x in batches():
            x = F.interpolate(
                x, size=(252, 252), mode="bilinear", align_corners=False, antialias=True
            )
            x = (
                x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            views = []
            for rotation in range(4):
                with torch.autocast(
                    "cuda", enabled=device == "cuda", dtype=torch.float16
                ):
                    tokens = encoder(
                        pixel_values=torch.rot90(x, rotation, (-2, -1)).contiguous()
                    ).last_hidden_state
                views.append(
                    torch.cat(
                        [
                            F.layer_norm(tokens[:, 0].float(), (768,)),
                            F.layer_norm(tokens[:, 1:].float().mean(1), (768,)),
                        ],
                        1,
                    )
                    .half()
                    .float()
                    .cpu()
                )
            chunks.append(torch.stack(views, 1))
        del encoder
        # Each row has four views, each with 1,536 DINOv2 features.
        view_features = torch.cat(chunks)
        base = np.zeros((len(files), len(classes)), np.float64)
        components = {"global": [], "efficient": [], "dino": []}
        for fold in range(5):
            # Every fold contributes one fifth of each model family weight.
            head = load(
                fold,
                "dino",
                nn.Sequential(
                    nn.Linear(1536, 1024),
                    nn.GELU(),
                    nn.Dropout(0.2),
                    nn.Linear(1024, len(classes)),
                ),
            )
            components["dino"].append(
                head(view_features.to(device)).softmax(-1).mean(1).cpu().numpy()
            )
            base += 0.10 / 5 * components["dino"][-1]
            del head
            for family in ["global", "efficient"]:
                net = load(fold, family, CNN(family))
                parts = []
                for x in batches():
                    with torch.autocast(
                        "cuda", enabled=device == "cuda", dtype=torch.float16
                    ):
                        logits = torch.stack(
                            [
                                net(torch.rot90(x, rotation, (-2, -1)))
                                for rotation in range(4)
                            ]
                        )
                    parts.append(logits.float().softmax(-1).mean(0).cpu().numpy())
                components[family].append(np.concatenate(parts))
                base += 0.45 / 5 * components[family][-1]
                del net
        if not args.neural_only:
            # Normalize before averaging so each orientation contributes equally.
            query_embeddings = F.normalize(
                F.normalize(view_features, dim=-1).mean(1), dim=1
            ).numpy()
            y = data["y"]
            _, knn = retrieve(
                data["features"][: len(y)], query_embeddings, y, len(classes)
            )
            base = 0.70 * base + 0.30 * knn
    if args.audit:
        np.savez(args.audit, ids=[p.stem for p in files], final=base, **components)
    assert np.allclose(base.sum(1), 1, atol=1e-5)
    with args.output.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "label"])
        writer.writerows(zip([p.stem for p in files], classes[base.argmax(1)]))


if __name__ == "__main__":
    main()
