# Classification metrics
import numpy as np

CLASS_NAMES = ["rock", "paper", "scissors"]


def confusion_matrix(y_true, y_pred, num_classes=3):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(np.asarray(y_true), np.asarray(y_pred)):
        cm[int(t), int(p)] += 1
    return cm


def per_class_scores(cm):
    tp = np.diag(cm).astype(float)
    pred_pos = cm.sum(axis=0).astype(float)
    actual_pos = cm.sum(axis=1).astype(float)
    precision = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    recall = np.divide(tp, actual_pos, out=np.zeros_like(tp), where=actual_pos > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1


def summarize(y_true, y_pred, class_names=CLASS_NAMES):
    cm = confusion_matrix(y_true, y_pred, len(class_names))
    precision, recall, f1 = per_class_scores(cm)
    out = {
        "n": int(cm.sum()),
        "accuracy": float(np.trace(cm) / max(cm.sum(), 1)),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": cm,
    }
    for i, name in enumerate(class_names):
        out[f"precision_{name}"] = float(precision[i])
        out[f"recall_{name}"] = float(recall[i])
        out[f"f1_{name}"] = float(f1[i])
    return out


def macro_f1(y_true, y_pred, num_classes=3):
    return float(per_class_scores(confusion_matrix(y_true, y_pred, num_classes))[2].mean())


def participant_bootstrap_ci(y_true, y_pred, participants, n_boot=1000, seed=0, alpha=0.05):
    y_true, y_pred, participants = map(np.asarray, (y_true, y_pred, participants))
    people = np.unique(participants)
    index_by_person = {p: np.flatnonzero(participants == p) for p in people}
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        chosen = rng.choice(people, size=len(people), replace=True)
        idx = np.concatenate([index_by_person[p] for p in chosen])
        scores.append(macro_f1(y_true[idx], y_pred[idx]))
    lo, hi = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def plot_confusion_matrix(cm, title, path, class_names=CLASS_NAMES):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
