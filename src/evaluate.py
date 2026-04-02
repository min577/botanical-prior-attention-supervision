"""
Evaluation: per-class metrics, confusion matrix, ROC-AUC, McNemar's test.
"""

import json
import argparse
import warnings
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve, auc
)
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

# Korean font setup
KOREAN_FONT_PATH = "/home/lab3/.fonts/NanumGothic-Regular.ttf"
if Path(KOREAN_FONT_PATH).exists():
    fm.fontManager.addfont(KOREAN_FONT_PATH)
    plt.rcParams["font.family"] = "NanumGothic"
    plt.rcParams["axes.unicode_minus"] = False

from config import (
    MODEL_CONFIGS, CHECKPOINT_DIR, RESULTS_DIR, FIGURES_DIR,
    CLASS_NAMES, CLASS_NAMES_KO, NUM_CLASSES, K_FOLDS
)
from dataset import get_dataloaders
from models import create_model

warnings.filterwarnings("ignore")


@torch.no_grad()
def get_predictions(model, loader, device):
    """Get all predictions, probabilities, and labels."""
    model.eval()
    all_probs, all_preds, all_labels = [], [], []

    for images, labels in loader:
        images = images.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(images)
        probs = F.softmax(outputs.float(), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.numpy())

    return np.array(all_preds), np.vstack(all_probs), np.array(all_labels)


def evaluate_model(model_name, device, fold=None):
    """Evaluate a model on the test set."""
    folds = [fold] if fold is not None else range(K_FOLDS)
    all_fold_results = []

    for f in folds:
        ckpt_path = CHECKPOINT_DIR / model_name / f"best_fold{f}.pt"
        if not ckpt_path.exists():
            print(f"  Checkpoint not found: {ckpt_path}, skipping fold {f}")
            continue

        model = create_model(model_name).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

        _, _, test_loader = get_dataloaders(f)
        preds, probs, labels = get_predictions(model, test_loader, device)

        report = classification_report(
            labels, preds, target_names=CLASS_NAMES,
            output_dict=True, zero_division=0
        )

        # ROC-AUC (one-vs-rest)
        try:
            roc_auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
        except ValueError:
            roc_auc = 0.0

        fold_result = {
            "fold": f,
            "accuracy": report["accuracy"],
            "macro_f1": report["macro avg"]["f1-score"],
            "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"],
            "roc_auc": roc_auc,
            "per_class": {
                cn: {
                    "precision": report[cn]["precision"],
                    "recall": report[cn]["recall"],
                    "f1": report[cn]["f1-score"],
                    "support": report[cn]["support"],
                }
                for cn in CLASS_NAMES
            },
            "predictions": preds.tolist(),
            "probabilities": probs.tolist(),
            "labels": labels.tolist(),
        }
        all_fold_results.append(fold_result)

        print(f"\n  Fold {f}: Acc={report['accuracy']:.4f}, "
              f"F1={report['macro avg']['f1-score']:.4f}, AUC={roc_auc:.4f}")
        for cn in CLASS_NAMES:
            r = report[cn]
            print(f"    {cn}: P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1-score']:.3f}")

        del model
        torch.cuda.empty_cache()

    if not all_fold_results:
        return None

    # Aggregate
    metrics = ["accuracy", "macro_f1", "macro_precision", "macro_recall", "roc_auc"]
    summary = {"model": model_name, "family": MODEL_CONFIGS[model_name]["family"]}
    for m in metrics:
        values = [r[m] for r in all_fold_results]
        summary[f"{m}_mean"] = float(np.mean(values))
        summary[f"{m}_std"] = float(np.std(values))

    summary["fold_results"] = all_fold_results

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / f"{model_name}_test_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"{model_name} Test Results (mean +/- std over {len(all_fold_results)} folds):")
    for m in metrics:
        print(f"  {m}: {summary[f'{m}_mean']:.4f} +/- {summary[f'{m}_std']:.4f}")
    print(f"{'='*60}")
    return summary


def plot_confusion_matrix(model_name, device, fold=0):
    """Plot confusion matrix for best fold."""
    ckpt_path = CHECKPOINT_DIR / model_name / f"best_fold{fold}.pt"
    model = create_model(model_name).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    _, _, test_loader = get_dataloaders(fold)
    preds, probs, labels = get_predictions(model, test_loader, device)

    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES_KO, yticklabels=CLASS_NAMES_KO, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=14)
    plt.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"cm_{model_name}.png", dpi=300)
    plt.close(fig)
    print(f"  Confusion matrix saved to {FIGURES_DIR / f'cm_{model_name}.png'}")

    del model
    torch.cuda.empty_cache()


def plot_roc_curves(model_name, device, fold=0):
    """Plot ROC curves (one-vs-rest) for best fold."""
    ckpt_path = CHECKPOINT_DIR / model_name / f"best_fold{fold}.pt"
    model = create_model(model_name).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    _, _, test_loader = get_dataloaders(fold)
    preds, probs, labels = get_predictions(model, test_loader, device)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, cn in enumerate(CLASS_NAMES):
        binary_labels = (labels == i).astype(int)
        fpr, tpr, _ = roc_curve(binary_labels, probs[:, i])
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{cn} (AUC={roc_auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves - {model_name}")
    ax.legend(loc="lower right")
    plt.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"roc_{model_name}.png", dpi=300)
    plt.close(fig)
    print(f"  ROC curves saved to {FIGURES_DIR / f'roc_{model_name}.png'}")

    del model
    torch.cuda.empty_cache()


def mcnemar_test(preds_a, preds_b, labels):
    """
    McNemar's test to check if two models have significantly different error rates.
    Returns chi2 statistic and p-value.
    """
    correct_a = (preds_a == labels)
    correct_b = (preds_b == labels)
    # b: A correct, B wrong; c: A wrong, B correct
    b = np.sum(correct_a & ~correct_b)
    c = np.sum(~correct_a & correct_b)
    if b + c == 0:
        return 0.0, 1.0
    chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - chi2.cdf(chi2_stat, df=1)
    return float(chi2_stat), float(p_value)


def compare_all_models(device):
    """Compare all trained models and generate summary table."""
    results = {}
    for model_name in MODEL_CONFIGS:
        result_path = RESULTS_DIR / f"{model_name}_test_results.json"
        if result_path.exists():
            with open(result_path) as f:
                results[model_name] = json.load(f)

    if not results:
        print("No results found. Train and evaluate models first.")
        return

    # Summary table
    print(f"\n{'='*90}")
    print(f"{'Model':<20} {'Family':<6} {'Accuracy':>10} {'F1-Macro':>10} {'AUC':>10}")
    print(f"{'-'*90}")
    for name, res in sorted(results.items(), key=lambda x: x[1].get("macro_f1_mean", 0), reverse=True):
        print(f"{name:<20} {res['family']:<6} "
              f"{res.get('accuracy_mean',0):.4f}±{res.get('accuracy_std',0):.4f} "
              f"{res.get('macro_f1_mean',0):.4f}±{res.get('macro_f1_std',0):.4f} "
              f"{res.get('roc_auc_mean',0):.4f}±{res.get('roc_auc_std',0):.4f}")
    print(f"{'='*90}")

    # Save as LaTeX table
    latex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Classification performance of CNN and ViT models on the test set (mean $\pm$ std over 5-fold CV).}",
        r"\label{tab:results}",
        r"\begin{tabular}{llcccc}",
        r"\hline",
        r"Model & Family & Accuracy & Precision & Recall & F1-Macro \\",
        r"\hline",
    ]
    for name, res in sorted(results.items(), key=lambda x: x[1].get("macro_f1_mean", 0), reverse=True):
        latex_lines.append(
            f"{name} & {res['family']} & "
            f"{res.get('accuracy_mean',0):.4f}$\\pm${res.get('accuracy_std',0):.4f} & "
            f"{res.get('macro_precision_mean',0):.4f}$\\pm${res.get('macro_precision_std',0):.4f} & "
            f"{res.get('macro_recall_mean',0):.4f}$\\pm${res.get('macro_recall_std',0):.4f} & "
            f"{res.get('macro_f1_mean',0):.4f}$\\pm${res.get('macro_f1_std',0):.4f} \\\\"
        )
    latex_lines += [r"\hline", r"\end{tabular}", r"\end{table}"]

    with open(RESULTS_DIR / "results_table.tex", "w") as f:
        f.write("\n".join(latex_lines))
    print(f"\nLaTeX table saved to {RESULTS_DIR / 'results_table.tex'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    if args.compare:
        compare_all_models(device)
    elif args.model:
        print(f"\nEvaluating {args.model}...")
        evaluate_model(args.model, device)
        plot_confusion_matrix(args.model, device)
        plot_roc_curves(args.model, device)
    else:
        # Evaluate all models
        for model_name in MODEL_CONFIGS:
            print(f"\n{'#'*60}")
            print(f"Evaluating {model_name}...")
            evaluate_model(model_name, device)
            try:
                plot_confusion_matrix(model_name, device)
                plot_roc_curves(model_name, device)
            except Exception as e:
                print(f"  Plot error for {model_name}: {e}")
        compare_all_models(device)


if __name__ == "__main__":
    main()
