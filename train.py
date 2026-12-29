"""Run: python train.py --gan-epochs 25 --cnn-epochs 10"""
import argparse, json, os, random
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch, torch.nn as nn
from sklearn import metrics as M
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, utils
from models import Z, generator, discriminator, detector, init_weights

p = argparse.ArgumentParser()
p.add_argument("--gan-epochs", type=int, default=25)
p.add_argument("--cnn-epochs", type=int, default=10)
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(42); np.random.seed(42); torch.manual_seed(42)
os.makedirs("checkpoints", exist_ok=True); os.makedirs("outputs", exist_ok=True)

def load(train):  # uint8 tensors, N x 3 x 32 x 32
    d = datasets.CIFAR10("data", train=train, download=True)
    return torch.from_numpy(d.data).permute(0, 3, 1, 2)

def scale(x):  # uint8 -> [-1, 1]
    return x.float() / 127.5 - 1

# ---- 1. DCGAN, trained on the CIFAR-10 training split only ----
G, D = generator().to(dev), discriminator().to(dev)
G.apply(init_weights); D.apply(init_weights)
oG = torch.optim.Adam(G.parameters(), 2e-4, (0.5, 0.999))
oD = torch.optim.Adam(D.parameters(), 2e-4, (0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
start, hist = 0, {"g": [], "d": []}
if os.path.exists("checkpoints/resume.pt"):  # continue after an interruption
    s = torch.load("checkpoints/resume.pt", map_location=dev)
    G.load_state_dict(s["G"]); D.load_state_dict(s["D"])
    oG.load_state_dict(s["oG"]); oD.load_state_dict(s["oD"])
    start, hist = s["epoch"], s["hist"]
fixed = torch.randn(64, Z, 1, 1, device=dev)
loader = DataLoader(load(True), 128, shuffle=True, drop_last=True)
for epoch in range(start, args.gan_epochs):
    gs, ds = 0, 0
    for real in loader:
        real = scale(real).to(dev)
        one = torch.ones(len(real), 1, device=dev)
        fake = G(torch.randn(len(real), Z, 1, 1, device=dev))
        lossD = bce(D(real), one) + bce(D(fake.detach()), one * 0)
        oD.zero_grad(); lossD.backward(); oD.step()
        lossG = bce(D(fake), one)
        oG.zero_grad(); lossG.backward(); oG.step()
        gs += lossG.item(); ds += lossD.item()
    hist["g"].append(gs / len(loader)); hist["d"].append(ds / len(loader))
    print(f"GAN {epoch+1}: G={hist['g'][-1]:.3f} D={hist['d'][-1]:.3f}")
    torch.save({"G": G.state_dict(), "D": D.state_dict(), "oG": oG.state_dict(),
                "oD": oD.state_dict(), "epoch": epoch + 1, "hist": hist}, "checkpoints/resume.pt")
    torch.save(G.state_dict(), "checkpoints/generator.pt")
    if (epoch + 1) % 5 == 0 or epoch + 1 == args.gan_epochs:
        with torch.no_grad():
            utils.save_image(G(fixed), "outputs/samples.png", normalize=True, value_range=(-1, 1))
            utils.save_image(G(fixed), f"outputs/samples_{epoch+1}.png", normalize=True, value_range=(-1, 1))
plt.plot(hist["g"], label="Generator"); plt.plot(hist["d"], label="Discriminator")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.savefig("outputs/gan_loss.png"); plt.close()

# ---- 2. Balanced detector data ----
# Real images come from the CIFAR-10 test split, which the GAN never saw.
# Each split gets its own freshly generated fakes, so nothing is shared.
G.eval()
real_all = load(False)[torch.randperm(10000)]

@torch.no_grad()
def make_fakes(n):
    out = []
    for i in range(0, n, 500):
        x = G(torch.randn(min(500, n - i), Z, 1, 1, device=dev))
        out.append(((x + 1) * 127.5).round().byte().cpu())  # same uint8 format as real
    return torch.cat(out)

def split(a, b):
    x = torch.cat([real_all[a:b], make_fakes(b - a)])
    y = torch.cat([torch.zeros(b - a), torch.ones(b - a)])  # 0 = real, 1 = AI
    return DataLoader(TensorDataset(x, y), 128, shuffle=True)

train_dl, val_dl, test_dl = split(0, 7000), split(7000, 8500), split(8500, 10000)

# ---- 3. CNN detector ----
C = detector().to(dev)
opt = torch.optim.Adam(C.parameters(), 1e-3)

@torch.no_grad()
def predict(dl):
    C.eval(); ys, ps = [], []
    for x, y in dl:
        ys += y.tolist(); ps += torch.sigmoid(C(scale(x).to(dev))).flatten().cpu().tolist()
    return np.array(ys), np.array(ps)

best, log = 0, {"train_acc": [], "val_acc": []}
for epoch in range(args.cnn_epochs):
    C.train(); right = total = 0
    for x, y in train_dl:
        y = y.to(dev); out = C(scale(x).to(dev)).flatten()
        loss = bce(out, y); opt.zero_grad(); loss.backward(); opt.step()
        right += ((out > 0).float() == y).sum().item(); total += len(y)
    yv, pv = predict(val_dl)
    val = M.accuracy_score(yv, pv > 0.5)
    log["train_acc"].append(right / total); log["val_acc"].append(val)
    print(f"CNN {epoch+1}: train={right/total:.3f} val={val:.3f}")
    if val > best:
        best = val; torch.save(C.state_dict(), "checkpoints/detector.pt")

# ---- 4. Test evaluation with the best checkpoint ----
C.load_state_dict(torch.load("checkpoints/detector.pt", map_location=dev))
y, prob = predict(test_dl); pred = prob > 0.5
res = {"accuracy": M.accuracy_score(y, pred), "precision": M.precision_score(y, pred, zero_division=0),
       "recall": M.recall_score(y, pred), "f1": M.f1_score(y, pred), "roc_auc": M.roc_auc_score(y, prob)}
json.dump({"test": res, **log}, open("outputs/metrics.json", "w"), indent=2)
M.ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["Real", "AI"])
plt.savefig("outputs/confusion.png"); plt.close()
M.RocCurveDisplay.from_predictions(y, prob); plt.savefig("outputs/roc.png"); plt.close()
print(res)
