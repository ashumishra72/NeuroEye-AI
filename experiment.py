"""Reproducible subject-held-out MPIIGaze pilot; no clinical claims."""
import argparse, io, json, re, zipfile
from pathlib import Path
import numpy as np
import scipy.io
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_split(z, subjects):
    xs, ys = [], []
    pattern = re.compile(r"^MPIIGaze/Data/Normalized/p(\d\d)/day\d+\.mat$")
    for name in sorted(z.namelist()):
        m = pattern.match(name)
        if not m or int(m.group(1)) not in subjects: continue
        d = scipy.io.loadmat(io.BytesIO(z.read(name)), squeeze_me=True, struct_as_record=False)["data"].left
        image = np.asarray(d.image, dtype=np.float32).reshape(-1, 36, 60)
        gaze = np.asarray(d.gaze, dtype=np.float32).reshape(-1, 3)
        if int(m.group(1)) < 13 and len(gaze) > 50: idx = np.linspace(0, len(gaze)-1, 50, dtype=int); image, gaze = image[idx], gaze[idx]
        
        valid = np.isfinite(gaze).all(axis=1) & (np.linalg.norm(gaze, axis=1) > 1e-8)
        xs.append(image[valid, None] / 255.0)
        ys.append(gaze[valid] / np.linalg.norm(gaze[valid], axis=1, keepdims=True))
    if not xs: raise ValueError("No normalized eye data for requested subjects")
    return torch.tensor(np.concatenate(xs)), torch.tensor(np.concatenate(ys))

def angular(pred, target):
    p = nn.functional.normalize(pred, dim=1)
    t = nn.functional.normalize(target, dim=1)
    return torch.rad2deg(torch.acos((p * t).sum(dim=1).clamp(-1, 1)))

def make_model():
    return nn.Sequential(nn.Conv2d(1, 8, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((3, 5)), nn.Flatten(), nn.Linear(240, 32), nn.ReLU(), nn.Linear(32, 3))

@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    return angular(model(x), y).mean().item()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, help="Path to authorized MPIIGaze.zip")
    args = parser.parse_args()
    torch.manual_seed(42); np.random.seed(42); torch.set_num_threads(2)
    with zipfile.ZipFile(args.zip) as z:
        train_x, train_y = load_split(z, set(range(13)))
        val_x, val_y = load_split(z, {13})
        test_x, test_y = load_split(z, {14})
    print("Samples:", len(train_y), len(val_y), len(test_y), flush=True)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=64, shuffle=True)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    best, best_state, curve, best_epoch = float("inf"), None, [], 0
    for epoch in range(1, 11):
        model.train()
        for x, y in loader:
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            opt.step()
        val = evaluate(model, val_x, val_y)
        curve.append(val)
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch}: val {val:.3f} deg", flush=True)
    model.load_state_dict(best_state)
    baseline = angular(train_y.mean(0).expand_as(test_y), test_y).mean().item()
    cnn = evaluate(model, test_x, test_y)
    result = {"train_n": len(train_y), "val_n": len(val_y), "test_n": len(test_y), "seed": 42, "best_epoch": best_epoch, "val_degrees": curve, "test_mean_baseline_degrees": baseline, "test_mean_cnn_degrees": cnn}
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(result, indent=2))
    torch.save(best_state, "results/cnn.pt")
    print(json.dumps(result, indent=2), flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(range(1, 11), curve, marker="o")
    axes[0].set(xlabel="Epoch", ylabel="Mean angular error (deg)", title="Validation: p13")
    axes[1].bar(["Train mean", "CNN"], [baseline, cnn], color=["#8899aa", "#247ba0"])
    axes[1].set(ylabel="Mean angular error (deg)", title="Held-out test: p14")
    fig.tight_layout()
    fig.savefig("results/evaluation.png", dpi=160)
    plt.close(fig)
if __name__ == "__main__": main()
