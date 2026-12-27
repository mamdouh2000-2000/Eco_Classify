"""Eco Classify AI — Train 300,000-Row Sensor & Sorting Random Forest + Fast-Forest + 9 High-DPI Charts."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, auc, brier_score_loss, classification_report,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

import config as cfg
from generate_sensor_dataset import ECO_STATES, SENSOR_FEATURES

SHORT_NAMES = [
    "IDLE", "PLAST_S3", "GLASS_S2", "PAPER_S1", "METAL_PT",
    "BIN1_FL", "BIN2_FL", "BIN3_FL", "BIN4_FL", "UNCERT",
]

plt.rcParams.update({
    "figure.facecolor": "#07141e",
    "axes.facecolor": "#0b1d2a",
    "axes.edgecolor": "#275062",
    "axes.labelcolor": "#cde7e7",
    "xtick.color": "#9ab7be",
    "ytick.color": "#9ab7be",
    "text.color": "#e5f5f5",
    "axes.grid": True,
    "grid.color": "#244757",
    "grid.alpha": 0.35,
    "font.size": 9,
})


def compile_fast_forest_source(clf: RandomForestClassifier, n_classes: int) -> str:
    inv = 1.0 / len(clf.estimators_)
    acc_vars = ",".join(f"t{i}" for i in range(n_classes))
    lines = ["def fast_predict_proba(x):", f"    {acc_vars}=" + "0.0," * (n_classes - 1) + "0.0"]
    for est in clf.estimators_:
        tr = est.tree_
        left, right, feat, thr = tr.children_left, tr.children_right, tr.feature, tr.threshold
        raw_v = tr.value[:, 0, :]

        def emit(node: int, indent: int):
            sp = "    " * indent
            l_id = int(left[node])
            if l_id == -1:
                row = raw_v[node]
                s = float(np.sum(row))
                if s <= 0.0:
                    lines.append(f"{sp}pass")
                    return
                assigns = [f"t{ci}+={float(v / s):.6f}" for ci, v in enumerate(row) if v > 0.0]
                lines.append(f"{sp}" + "; ".join(assigns))
                return
            lines.append(f"{sp}if x[{int(feat[node])}] <= {float(thr[node]):.7g}:")
            emit(l_id, indent + 1)
            lines.append(f"{sp}else:")
            emit(int(right[node]), indent + 1)

        emit(0, 1)
    ret_expr = ", ".join(f"t{i}*{inv:.8f}" for i in range(n_classes))
    lines.append(f"    return ({ret_expr})")
    return "\n".join(lines) + "\n"


def load_dataset():
    xs, ys = [], []
    with cfg.SENSOR_DATASET_CSV.open("r", encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        f_idx = [hdr.index(c) for c in SENSOR_FEATURES]
        y_idx = hdr.index("state_id")
        for row in rd:
            xs.append([float(row[i]) for i in f_idx])
            ys.append(int(row[y_idx]))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)


def save_cm_csv(path: Path, cm: np.ndarray, names: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Actual / Predicted"] + names)
        for i, row in enumerate(cm):
            w.writerow([names[i]] + [int(v) for v in row])


def save_cr_csv(path: Path, rep_dict: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Class", "Precision", "Recall", "F1-Score", "Support"])
        for k, v in rep_dict.items():
            if isinstance(v, dict):
                w.writerow([k, round(v["precision"], 4), round(v["recall"], 4), round(v["f1-score"], 4), int(v["support"])])


def main():
    t0 = time.time()
    X, y = load_dataset()
    n_classes = len(ECO_STATES)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    tree_steps = [10, 20, 32, 48]
    tr_f1s, te_f1s, te_losses = [], [], []
    clf = RandomForestClassifier(
        n_estimators=10, max_depth=13, min_samples_leaf=4,
        max_features="sqrt", random_state=42, n_jobs=-1, warm_start=True,
    )
    for nt in tree_steps:
        clf.set_params(n_estimators=nt)
        clf.fit(X_tr, y_tr)
        p_tr = clf.predict(X_tr)
        pr_te = clf.predict_proba(X_te)
        p_te = np.argmax(pr_te, axis=1)
        tr_f1s.append(float(f1_score(y_tr, p_tr, average="macro")))
        te_f1s.append(float(f1_score(y_te, p_te, average="macro")))
        te_losses.append(float(log_loss(y_te, pr_te, labels=list(range(n_classes)))))
        print(f"[ECO_AI] Trees={nt:2d} | Train F1={tr_f1s[-1]:.4f} | Val F1={te_f1s[-1]:.4f} | LogLoss={te_losses[-1]:.4f}")

    probs = clf.predict_proba(X_te)
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_te, preds))
    mf1 = float(f1_score(y_te, preds, average="macro"))
    mprec = float(precision_score(y_te, preds, average="macro"))
    mrec = float(recall_score(y_te, preds, average="macro"))
    ll_final = float(log_loss(y_te, probs, labels=list(range(n_classes))))
    y_bin_oh = label_binarize(y_te, classes=list(range(n_classes)))
    m_roc = float(roc_auc_score(y_bin_oh, probs, average="macro", multi_class="ovr"))
    cm = confusion_matrix(y_te, preds, labels=list(range(n_classes)))
    rep_dict = classification_report(y_te, preds, target_names=SHORT_NAMES, output_dict=True, zero_division=0)
    rep_txt = classification_report(y_te, preds, target_names=SHORT_NAMES, zero_division=0)

    y_alert_true = (y_te >= 5).astype(int)
    p_alert = np.clip(np.sum(probs[:, 5:], axis=1), 0.0, 1.0)
    y_alert_pred = (p_alert >= 0.5).astype(int)
    bin_acc = float(accuracy_score(y_alert_true, y_alert_pred))
    bin_f1 = float(f1_score(y_alert_true, y_alert_pred))
    brier = float(brier_score_loss(y_alert_true, p_alert))
    cm_bin = confusion_matrix(y_alert_true, y_alert_pred)

    ff_src = compile_fast_forest_source(clf, n_classes)
    cfg.FAST_FOREST_PY.write_text(ff_src, encoding="utf-8")
    ns = {}
    exec(compile(ff_src, str(cfg.FAST_FOREST_PY), "exec"), ns)
    fast_fn = ns["fast_predict_proba"]

    sample_vecs = [tuple(float(v) for v in X_te[i]) for i in range(400)]
    t_f0 = time.perf_counter()
    for xv in sample_vecs:
        fast_fn(xv)
    fast_ms = round(((time.perf_counter() - t_f0) / len(sample_vecs)) * 1000.0, 4)

    t_s0 = time.perf_counter()
    for i in range(50):
        clf.predict_proba(X_te[i:i+1])
    sk_ms = round(((time.perf_counter() - t_s0) / 50.0) * 1000.0, 3)

    joblib.dump({"model": clf, "features": SENSOR_FEATURES, "classes": SHORT_NAMES}, cfg.SENSOR_MODEL_JOBLIB, compress=3)

    thr_vals = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    max_p = np.max(probs, axis=1)
    thr_curve = []
    for tv in thr_vals:
        mask = max_p >= tv
        cov = float(np.mean(mask))
        t_acc = float(accuracy_score(y_te[mask], preds[mask])) if np.any(mask) else 1.0
        thr_curve.append({"threshold": tv, "accuracy": round(t_acc, 5), "coverage": round(cov, 5)})

    out_dir = cfg.SENSOR_REPORTS_DIR

    # 1
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    us_means = [X[y == i, 2:6].mean(axis=0) for i in range(n_classes)]
    x_pos = np.arange(n_classes); w = 0.2
    for b, (col, lbl) in enumerate(zip(["#7cf2c7", "#58e7e1", "#b5a0ff", "#ffbd85"], ["US1 Plastic (Real)", "US2 Glass (Real)", "US3 Paper (Sim)", "US4 Metal (Sim)"])):
        ax.bar(x_pos + (b - 1.5) * w, [m[b] for m in us_means], width=w, label=lbl, color=col, alpha=0.9)
    ax.axhline(15.0, color="#ff7f93", linestyle="--", linewidth=1.6, label="Bin Full Threshold (15 cm)")
    ax.set_xticks(x_pos); ax.set_xticklabels(SHORT_NAMES, rotation=28, ha="right")
    ax.set_ylabel("Mean Distance (cm)"); ax.set_title("01 — Ultrasonic 4-Bin Distance Operating Regimes Across 10 States")
    ax.legend(fontsize=7.5, ncol=3, loc="upper right")
    fig.tight_layout(); fig.savefig(out_dir / "01_ultrasonic_operating_regimes.png"); plt.close(fig)

    # 2
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150)
    a1.barh(SHORT_NAMES, [X[y == i, 8].mean() for i in range(n_classes)], color="#58e7e1", alpha=0.88)
    a1.axvline(0.75, color="#ffbd85", linestyle="--", label="Sort Min Conf (0.75)")
    a1.axvline(0.35, color="#ff7f93", linestyle=":", label="AI Detect Conf (0.35)")
    a1.set_title("Vision Confidence Profile"); a1.set_xlabel("Mean Confidence"); a1.legend(fontsize=7.5)
    a2.barh(SHORT_NAMES, [X[y == i, 6].mean() for i in range(n_classes)], color="#7cf2c7", alpha=0.88)
    a2.set_title("Conveyor Motor PWM Speed Profile"); a2.set_xlabel("Mean Speed (%)")
    fig.suptitle("02 — Vision Confidence Thresholds & Conveyor Speed Regimes", y=1.01)
    fig.tight_layout(); fig.savefig(out_dir / "02_vision_and_motor_regimes.png"); plt.close(fig)

    # 3
    fig, ax = plt.subplots(figsize=(8.5, 7.2), dpi=150)
    im = ax.imshow(cm, cmap="YlGnBu")
    ax.set_xticks(range(n_classes)); ax.set_yticks(range(n_classes))
    ax.set_xticklabels(SHORT_NAMES, rotation=35, ha="right"); ax.set_yticklabels(SHORT_NAMES)
    ax.set_xlabel("Predicted State"); ax.set_ylabel("True State")
    ax.set_title(f"03 — 10-Class Sensor & Sorting Confusion Matrix (Acc={acc*100:.2f}%, N={len(y_te):,})")
    thresh = cm.max() * 0.5
    for i in range(n_classes):
        for j in range(n_classes):
            val = cm[i, j]
            ax.text(j, i, f"{val:,}", ha="center", va="center", fontsize=7.5, color="#06111a" if val > thresh else "#e5f5f5")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(out_dir / "03_confusion_matrix_10class.png"); plt.close(fig)

    # 4
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.8, 4.4), dpi=150)
    a1.imshow(cm_bin, cmap="PuBuGn")
    a1.set_xticks([0, 1]); a1.set_yticks([0, 1])
    a1.set_xticklabels(["Normal / Sort", "Bin Full / Hold"]); a1.set_yticklabels(["Normal / Sort", "Bin Full / Hold"])
    for i in range(2):
        for j in range(2):
            a1.text(j, i, f"{cm_bin[i, j]:,}", ha="center", va="center", fontsize=11, fontweight="bold", color="#06111a" if cm_bin[i, j] > cm_bin.max()/2 else "#e5f5f5")
    a1.set_title(f"Binary Safety Alert CM (Acc={bin_acc*100:.2f}%, F1={bin_f1:.4f})")
    pt, pp = calibration_curve(y_alert_true, p_alert, n_bins=10)
    a2.plot([0, 1], [0, 1], "--", color="#8ba3ad", label="Perfect Calibration")
    a2.plot(pp, pt, "o-", color="#7cf2c7", linewidth=2, label=f"Eco RF (Brier={brier:.5f})")
    a2.set_xlabel("Predicted Probability"); a2.set_ylabel("Observed Frequency"); a2.set_title("Probability Calibration Curve"); a2.legend()
    fig.suptitle("04 — Binary Bin-Full / Safety Alert Matrix & Calibration", y=1.01)
    fig.tight_layout(); fig.savefig(out_dir / "04_binary_alert_and_calibration.png"); plt.close(fig)

    # 5
    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=150)
    xp = np.arange(n_classes); bw = 0.26
    ax.bar(xp - bw, [rep_dict[c]["precision"] * 100 for c in SHORT_NAMES], bw, label="Precision %", color="#58e7e1")
    ax.bar(xp,      [rep_dict[c]["recall"] * 100 for c in SHORT_NAMES],    bw, label="Recall %",    color="#7cf2c7")
    ax.bar(xp + bw, [rep_dict[c]["f1-score"] * 100 for c in SHORT_NAMES],  bw, label="F1-Score %",  color="#b5a0ff")
    ax.set_ylim(82, 101.0); ax.set_xticks(xp); ax.set_xticklabels(SHORT_NAMES, rotation=28, ha="right")
    ax.set_ylabel("Score (%)"); ax.set_title("05 — Per-Class Precision, Recall & F1-Score Across 10 States"); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "05_per_class_precision_recall_f1.png"); plt.close(fig)

    # 6
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.3), dpi=150)
    a1.plot(tree_steps, tr_f1s, "o-", color="#7cf2c7", linewidth=2, label="Train Macro-F1")
    a1.plot(tree_steps, te_f1s, "s-", color="#58e7e1", linewidth=2, label="Val Macro-F1")
    a1.set_xlabel("Trees"); a1.set_ylabel("Macro F1"); a1.set_title("Ensemble F1 Convergence"); a1.legend()
    a2.plot(tree_steps, te_losses, "d-", color="#ffbd85", linewidth=2, label="Val Multi-Class Log-Loss")
    a2.set_xlabel("Trees"); a2.set_ylabel("Log-Loss"); a2.set_title("Cross-Entropy Log-Loss Decay"); a2.legend()
    fig.suptitle("06 — 300,000-Row Random Forest Convergence Curves", y=1.01)
    fig.tight_layout(); fig.savefig(out_dir / "06_training_curves_f1_logloss.png"); plt.close(fig)

    # 7
    fig, ax = plt.subplots(figsize=(7.8, 5.4), dpi=150)
    cmap = plt.cm.cool(np.linspace(0.05, 0.95, n_classes))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin_oh[:, i], probs[:, i])
        ax.plot(fpr, tpr, color=cmap[i], linewidth=1.6, label=f"{SHORT_NAMES[i]} (AUC={auc(fpr, tpr):.4f})")
    ax.plot([0, 1], [0, 1], "--", color="#55717d")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"07 — One-vs-Rest ROC-AUC Curves (Macro AUC={m_roc:.5f})")
    ax.legend(fontsize=7.2, loc="lower right", ncol=2)
    fig.tight_layout(); fig.savefig(out_dir / "07_roc_auc_multiclass.png"); plt.close(fig)

    # 8
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=150)
    imps = clf.feature_importances_; order = np.argsort(imps)
    ax.barh([SENSOR_FEATURES[i] for i in order], imps[order] * 100.0, color="#7cf2c7")
    ax.set_xlabel("Gini Feature Importance (%)"); ax.set_title("08 — Sensor & Vision Feature Importance Ranking")
    fig.tight_layout(); fig.savefig(out_dir / "08_feature_importance.png"); plt.close(fig)

    # 9
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.8, 4.3), dpi=150)
    a1.bar(["Sklearn RF", "Compiled Fast-Forest"], [sk_ms, fast_ms], color=["#b5a0ff", "#7cf2c7"], width=0.5)
    a1.set_ylabel("Inference Latency (ms)"); a1.set_title(f"Edge Speedup ({sk_ms/max(fast_ms,1e-4):.1f}x Faster)")
    for idx_b, val_b in enumerate([sk_ms, fast_ms]):
        a1.text(idx_b, val_b, f"{val_b} ms", ha="center", va="bottom", fontweight="bold")
    a2.plot([t["threshold"] for t in thr_curve], [t["accuracy"] * 100 for t in thr_curve], "o-", color="#58e7e1", label="Accuracy %")
    a2.plot([t["threshold"] for t in thr_curve], [t["coverage"] * 100 for t in thr_curve], "s--", color="#ffbd85", label="Coverage %")
    a2.set_xlabel("Confidence Threshold"); a2.set_ylabel("Percentage (%)"); a2.set_title("Confidence Threshold Trade-Off"); a2.legend()
    fig.suptitle("09 — Raspberry Pi Edge Latency & Decision Confidence Curve", y=1.01)
    fig.tight_layout(); fig.savefig(out_dir / "09_latency_and_threshold_curve.png"); plt.close(fig)

    save_cm_csv(out_dir / "confusion_matrix_sensors.csv", cm, SHORT_NAMES)
    save_cr_csv(out_dir / "classification_report_sensors.csv", rep_dict)
    (out_dir / "classification_report_full.txt").write_text(
        f"=== ECO CLASSIFY AI — 300,000-ROW SENSOR & SORTING EDGE-AI REPORT ===\n"
        f"Accuracy={acc*100:.2f}% | Macro F1={mf1:.4f} | ROC-AUC={m_roc:.5f} | Fast-Forest={fast_ms} ms\n"
        f"Binary Bin-Full/Hold Alert: Acc={bin_acc*100:.2f}% | F1={bin_f1:.4f} | Brier={brier:.5f}\n\n" + rep_txt,
        encoding="utf-8",
    )

    summary = {
        "model_name": "Eco Classify Sensor & Sorting Random Forest (48 Trees -> Fast-Forest)",
        "dataset_rows": int(len(X)), "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
        "num_classes": n_classes, "class_names": SHORT_NAMES, "features": SENSOR_FEATURES,
        "accuracy": round(acc, 5), "macro_f1": round(mf1, 5),
        "macro_precision": round(mprec, 5), "macro_recall": round(mrec, 5),
        "macro_roc_auc": round(m_roc, 5), "log_loss": round(ll_final, 5),
        "binary_alert_accuracy": round(bin_acc, 5), "binary_alert_f1": round(bin_f1, 5), "brier_score": round(brier, 5),
        "fast_ms": fast_ms, "sklearn_ms": sk_ms, "threshold_curve": thr_curve,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Acc={acc*100:.2f}% | Macro F1={mf1:.4f} | Fast-Forest={fast_ms} ms | Time={summary['runtime_seconds']}s")


if __name__ == "__main__":
    main()
