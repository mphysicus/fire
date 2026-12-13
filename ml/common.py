import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from torch import nn

OUT = Path(__file__).resolve().parent / "results"
SETTINGS = {
    "seed": 0,
    "lr": 1e-3,
    "l2_weight_decay": 1e-3,
    "batch_size": 64,
    "max_epochs": 500,
    "patience": 20,
    "val_fraction": 0.2,
    "optimizer": "Adam",
    "loss": "BCEWithLogits",
    "early_stopping": "on validation loss, split from training data, stratified by class and system",
}
INDICATORS = {"tau_var": "Kendall tau (variance)", "tau_ac1": "Kendall tau (lag-1 AC)"}
SYSTEMS = {0: "supercritical", 1: "subcritical"}


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32)


def fit(model, x, y, strata):
    s = SETTINGS
    itr, iva = train_test_split(
        np.arange(len(y)),
        test_size=s["val_fraction"],
        stratify=strata,
        random_state=s["seed"],
    )
    xt, yt, xv, yv = tensor(x[itr]), tensor(y[itr]), tensor(x[iva]), tensor(y[iva])
    opt = torch.optim.Adam(
        model.parameters(), lr=s["lr"], weight_decay=s["l2_weight_decay"]
    )
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, wait, hist = np.inf, None, 0, []
    for _ in range(s["max_epochs"]):
        model.train()
        for b in torch.randperm(len(yt)).split(s["batch_size"]):
            opt.zero_grad()
            loss_fn(model(xt[b]), yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            hist.append((loss_fn(model(xt), yt).item(), loss_fn(model(xv), yv).item()))
        if hist[-1][1] < best:
            best, best_state, wait = hist[-1][1], copy.deepcopy(model.state_dict()), 0
        elif (wait := wait + 1) >= s["patience"]:
            break
    model.load_state_dict(best_state)
    return np.array(hist)


def evaluate(name, scores, test, out):
    y, sys_ = test["y"], test["system"]
    methods = {name: scores} | {
        lab: test[k] for k, lab in INDICATORS.items() if k in test
    }
    groups = {"overall": np.ones_like(y, bool)} | {
        n: sys_ == c for c, n in SYSTEMS.items()
    }
    auc = {
        m: {g: roc_auc_score(y[sel], s[sel]) for g, sel in groups.items()}
        for m, s in methods.items()
    }

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
    for ax, (g, sel) in zip(axs, groups.items()):
        for m, s in methods.items():
            fpr, tpr, _ = roc_curve(y[sel], s[sel])
            ax.plot(fpr, tpr, label=f"{m} (AUC = {auc[m][g]:.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set(title=g, xlabel="false positive rate", aspect="equal")
        ax.legend(fontsize=8, loc="lower right")
    axs[0].set_ylabel("true positive rate")
    fig.suptitle(f"Task C: forced vs null, held-out test set ({name})")
    fig.tight_layout()
    fig.savefig(out / "roc.png", dpi=150)
    return auc


def run(name, model):
    p = argparse.ArgumentParser(description=f"Train and evaluate the Task C {name}.")
    p.add_argument("train"), p.add_argument("test")
    a = p.parse_args()
    tr, te = dict(np.load(a.train)), dict(np.load(a.test))

    hist = fit(model, tr["x"], tr["y"], 2 * tr["y"] + tr["system"])
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(
            model(tensor(te["x"]))
        ).numpy()  # P(forced): direction fixed by training

    out = OUT / name.lower()
    out.mkdir(parents=True, exist_ok=True)
    auc = evaluate(name, scores, te, out)
    torch.save(model.state_dict(), out / "model.pt")
    np.savetxt(
        out / "history.csv",
        hist,
        delimiter=",",
        header="train_loss,val_loss",
        fmt="%.6g",
    )
    np.savetxt(
        out / "test_predictions.csv",
        np.c_[np.arange(len(scores)), te["system"], te["y"], scores],
        delimiter=",",
        header="record,system,label,score",
        fmt=["%d", "%d", "%d", "%.6g"],
    )
    (out / "results.json").write_text(
        json.dumps(
            {
                "model": repr(model),
                "n_params": sum(q.numel() for q in model.parameters()),
                "train_file": a.train,
                "test_file": a.test,
                "n_train": len(tr["y"]),
                "n_test": len(te["y"]),
                "epochs_run": len(hist),
                "best_epoch": int(hist[:, 1].argmin()) + 1,
                "settings": SETTINGS,
                "auc": auc,
            },
            indent=2,
        )
    )
    print(f"{name}: stopped after {len(hist)} epochs (best {hist[:, 1].argmin() + 1})")
    for m, r in auc.items():
        print(f"  {m:24s} " + "  ".join(f"{g} {v:.3f}" for g, v in r.items()))
