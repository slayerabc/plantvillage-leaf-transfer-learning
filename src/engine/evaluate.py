from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


class EvaluateEngine:
    """Accumulate predictions batch by batch, then compute all metrics at once.

    Usage:
        m = ClassificationMetrics(class_names)
        for X, y in loader:
            m.update(model(X), y)          # logits (N, C) and labels (N,)
        print(m.compute())
        m.plot_confusion_matrix("results/cm.png")
    """

    def __init__(self, class_names):
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.labels = list(range(self.num_classes))
        self.reset()

    def reset(self):
        self._y_true, self._probs = [], []

    # ---------- collect ----------
    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor):
        """logits: (N, C) raw model outputs. targets: (N,) class indices."""
        self._probs.append(torch.softmax(logits.detach().float(), dim=1).cpu().numpy())
        self._y_true.append(targets.detach().cpu().numpy())

    @property
    def y_true(self):
        return np.concatenate(self._y_true)

    @property
    def probs(self):
        return np.concatenate(self._probs)

    @property
    def y_pred(self):
        return self.probs.argmax(axis=1)

    # ---------- metrics ----------
    def accuracy(self):
        return float(accuracy_score(self.y_true, self.y_pred))

    def precision_recall_f1(self, average: Literal["micro", "macro", "weighted"] = "macro"):
        """average: 'macro' (each class equal), 'weighted' (by support) or 'micro'."""
        p, r, f1, _ = precision_recall_fscore_support(
            self.y_true, self.y_pred, labels=self.labels, average=average, zero_division=0
        )
        return float(p), float(r), float(f1)

    def per_class(self) -> pd.DataFrame:
        """Precision / recall / F1 / support / ROC-AUC for every class."""
        p, r, f1, support = precision_recall_fscore_support(
            self.y_true, self.y_pred, labels=self.labels, zero_division=0
        )
        return pd.DataFrame(
            {
                "precision": p,
                "recall": r,
                "f1": f1,
                "support": support,
                "roc_auc": self._per_class_auc(),
            },
            index=self.class_names,
        )

    def confusion_matrix(self, normalize=False):
        """Rows = true class, columns = predicted class. normalize=True -> each row sums to 1."""
        cm = confusion_matrix(self.y_true, self.y_pred, labels=self.labels)
        if not normalize:
            return cm
        row_sums = cm.sum(axis=1, keepdims=True)
        return np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float), where=row_sums > 0)

    def _per_class_auc(self):
        """One-vs-rest AUC per class. NaN when a class has no positives or no negatives."""
        y, probs = self.y_true, self.probs
        aucs = []
        for c in self.labels:
            binary = (y == c).astype(int)
            if binary.sum() == 0 or binary.sum() == len(binary):
                aucs.append(np.nan)
            else:
                aucs.append(roc_auc_score(binary, probs[:, c]))
        return np.array(aucs)

    def roc_auc(self, average="macro"):
        """Multi-class ROC-AUC (one-vs-rest). Classes missing from y_true are skipped."""
        aucs = self._per_class_auc()
        valid = ~np.isnan(aucs)
        if not valid.any():
            return float("nan")
        if average == "weighted":
            support = np.bincount(self.y_true, minlength=self.num_classes)
            return float(np.average(aucs[valid], weights=support[valid]))
        return float(aucs[valid].mean())

    def compute(self) -> dict:
        p, r, f1 = self.precision_recall_f1("macro")
        wp, wr, wf1 = self.precision_recall_f1("weighted")
        return {
            "num_samples": int(len(self.y_true)),
            "accuracy": self.accuracy(),
            "precision_macro": p,
            "recall_macro": r,
            "f1_macro": f1,
            "precision_weighted": wp,
            "recall_weighted": wr,
            "f1_weighted": wf1,
            "roc_auc_macro": self.roc_auc("macro"),
            "roc_auc_weighted": self.roc_auc("weighted"),
        }

    # ---------- plots ----------
    def plot_confusion_matrix(self, path, normalize=True):
        cm = self.confusion_matrix(normalize=normalize)
        n = self.num_classes
        size = max(8, n * 0.45)

        fig, ax = plt.subplots(figsize=(size, size))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(self.class_names, rotation=90, fontsize=7)
        ax.set_yticklabels(self.class_names, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion matrix" + (" (row-normalised)" if normalize else ""))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        self._save(fig, path)

    def plot_roc(self, path, class_indices=None, k=5):
        """ROC curves one-vs-rest. Default: the k classes with the lowest AUC (the interesting ones)."""
        aucs = self._per_class_auc()
        if class_indices is None:
            order = np.argsort(np.where(np.isnan(aucs), np.inf, aucs))
            class_indices = [int(c) for c in order[:k] if not np.isnan(aucs[c])]

        fig, ax = plt.subplots(figsize=(6, 6))
        for c in class_indices:
            fpr, tpr, _ = roc_curve((self.y_true == c).astype(int), self.probs[:, c])
            ax.plot(fpr, tpr, label=f"{self.class_names[c]} (AUC={aucs[c]:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC curves (one-vs-rest)")
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        self._save(fig, path)

    @staticmethod
    def _save(fig, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)