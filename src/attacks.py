"""Ataque de inferencia de pertenencia (MIA) por umbral de pérdida y shadow models."""

from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader

from src.data import make_tensor_dataset
from src.metrics import compute_per_sample_losses
from src.models import build_model, get_criterion


def _best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Encuentra el umbral que maximiza la exactitud sobre un conjunto balanceado."""
    fpr, tpr, thresholds = roc_curve(labels, scores)
    best_idx = int(np.argmax(tpr - fpr))
    return float(thresholds[best_idx])


def _fast_roc_auc_from_scores(
    member_scores: np.ndarray,
    non_member_scores: np.ndarray,
) -> float:
    """Calcula ROC-AUC exacto (con manejo de empates) mediante rangos de Mann-Whitney."""
    n_pos = len(member_scores)
    n_neg = len(non_member_scores)
    combined = np.concatenate([member_scores, non_member_scores])
    ranks = rankdata(combined, method="average")
    rank_sum_pos = float(np.sum(ranks[:n_pos]))
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def bootstrap_mia_auc_ci(
    member_scores: np.ndarray,
    non_member_scores: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Calcula el intervalo de confianza del AUC por bootstrap estratificado."""
    if n_resamples < 100:
        raise ValueError("n_resamples debe ser >= 100 para un IC por bootstrap confiable.")

    rng = np.random.default_rng(seed)
    n_pos = len(member_scores)
    n_neg = len(non_member_scores)
    aucs = np.empty(n_resamples, dtype=np.float64)

    # Cálculo vectorizado por bloques de Mann-Whitney exacto (idéntico a roc_auc_score).
    chunk_size = 200
    for start in range(0, n_resamples, chunk_size):
        end = min(start + chunk_size, n_resamples)
        b = end - start
        pos_idx = rng.integers(0, n_pos, size=(b, n_pos))
        neg_idx = rng.integers(0, n_neg, size=(b, n_neg))
        pos_s = member_scores[pos_idx][:, :, None]
        neg_s = non_member_scores[neg_idx][:, None, :]
        aucs[start:end] = ((pos_s > neg_s) + 0.5 * (pos_s == neg_s)).mean(axis=(1, 2))

    low = float(np.percentile(aucs, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(aucs, 100.0 * (1.0 - alpha / 2.0)))
    return low, high


@torch.no_grad()
def _extract_shadow_features(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Extrae vector de características MIA por muestra: [loss, conf_true, entropy]."""
    was_training = model.training
    model.eval()
    x_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device).unsqueeze(1)
    logits = model(x_t)
    losses = nn.BCEWithLogitsLoss(reduction="none")(logits, y_t).cpu().numpy().ravel()
    probs = torch.sigmoid(logits).cpu().numpy().ravel()
    if was_training:
        model.train()

    y_arr = np.asarray(y, dtype=np.float64)
    p_clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    conf_true = np.where(y_arr == 1.0, p_clipped, 1.0 - p_clipped)
    entropy = -(
        p_clipped * np.log(p_clipped) + (1.0 - p_clipped) * np.log(1.0 - p_clipped)
    )
    return np.column_stack([losses, conf_true, entropy])


def fit_shadow_attack_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_name: str,
    n_shadows: int = 5,
    epochs: int = 60,
    batch_size: int = 16,
    learning_rate: float = 0.05,
    momentum: float = 0.0,
    weight_decay: float = 0.0,
    seed: int = 42,
    device: str = "cpu",
) -> LogisticRegression:
    """Entrena ``n_shadows`` modelos sombra sobre mitades aleatorias de train.

    Cada modelo sombra se entrena sobre una mitad estratificada (IN) y se evalúa
    también sobre la mitad complementaria no vista (OUT), ajustando un clasificador
    binario de pertenencia sobre ``[loss, conf_true, entropy]``.
    """
    torch_device = torch.device(device)
    in_features = X_train.shape[1]
    shadow_features: list[np.ndarray] = []
    shadow_labels: list[np.ndarray] = []

    for s_idx in range(n_shadows):
        shadow_seed = seed + 5000 + s_idx * 37
        X_in, X_out, y_in, y_out = train_test_split(
            X_train,
            y_train,
            test_size=0.5,
            stratify=y_train,
            random_state=shadow_seed,
        )

        torch.manual_seed(shadow_seed)
        shadow_model = build_model(model_name, in_features=in_features).to(torch_device)
        gen = torch.Generator(device="cpu").manual_seed(shadow_seed)
        loader = DataLoader(
            make_tensor_dataset(X_in, y_in),
            batch_size=min(batch_size, len(X_in)),
            shuffle=True,
            generator=gen,
        )
        criterion = get_criterion()
        optimizer = torch.optim.SGD(
            shadow_model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
        )

        shadow_model.train()
        for _ in range(epochs):
            for x_b, y_b in loader:
                x_b = x_b.to(torch_device)
                y_b = y_b.to(torch_device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(shadow_model(x_b), y_b)
                loss.backward()
                optimizer.step()

        feat_in = _extract_shadow_features(shadow_model, X_in, y_in, device=torch_device)
        feat_out = _extract_shadow_features(
            shadow_model, X_out, y_out, device=torch_device
        )
        shadow_features.append(feat_in)
        shadow_features.append(feat_out)
        shadow_labels.append(np.ones(len(X_in), dtype=np.int64))
        shadow_labels.append(np.zeros(len(X_out), dtype=np.int64))

    X_att = np.vstack(shadow_features)
    y_att = np.concatenate(shadow_labels)
    attack_clf = LogisticRegression(max_iter=500, random_state=seed)
    attack_clf.fit(X_att, y_att)
    return copy.deepcopy(attack_clf)


def evaluate_membership_inference_attack(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    bootstrap_resamples: int = 1000,
    shadow_attack_model: LogisticRegression | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Ejecuta MIA por umbral de pérdida (con IC bootstrap) y opcionalmente shadow models.

    Compara las pérdidas BCE del modelo global final sobre entrenamiento (miembros = 1)
    y test no visto (no miembros = 0).

    Returns:
        Diccionario con ``mia_auc``, ``mia_auc_ci_low``, ``mia_auc_ci_high``,
        ``mia_accuracy``, ``mia_shadow_auc`` (si se entrega ``shadow_attack_model``),
        ``mean_train_loss`` y ``mean_test_loss``.
    """
    train_losses = compute_per_sample_losses(model, X_train, y_train, device=device)
    test_losses = compute_per_sample_losses(model, X_test, y_test, device=device)

    member_scores = -train_losses
    non_member_scores = -test_losses

    all_labels = np.concatenate(
        [
            np.ones(len(train_losses), dtype=np.int64),
            np.zeros(len(test_losses), dtype=np.int64),
        ]
    )
    all_scores = np.concatenate([member_scores, non_member_scores])
    mia_auc = float(roc_auc_score(all_labels, all_scores))
    ci_low, ci_high = bootstrap_mia_auc_ci(
        member_scores=member_scores,
        non_member_scores=non_member_scores,
        n_resamples=bootstrap_resamples,
        seed=seed,
    )

    rng = np.random.default_rng(seed)
    n_eval = min(len(train_losses), len(test_losses))
    member_idx = rng.choice(len(train_losses), size=n_eval, replace=False)
    non_member_idx = rng.choice(len(test_losses), size=n_eval, replace=False)

    bal_scores = np.concatenate(
        [member_scores[member_idx], non_member_scores[non_member_idx]]
    )
    bal_labels = np.concatenate(
        [
            np.ones(n_eval, dtype=np.int64),
            np.zeros(n_eval, dtype=np.int64),
        ]
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_accs: list[float] = []
    for fit_idx, eval_idx in skf.split(bal_scores, bal_labels):
        threshold = _best_threshold(bal_scores[fit_idx], bal_labels[fit_idx])
        preds = (bal_scores[eval_idx] >= threshold).astype(np.int64)
        fold_accs.append(float(accuracy_score(bal_labels[eval_idx], preds)))

    shadow_auc = float("nan")
    if shadow_attack_model is not None:
        feat_train = _extract_shadow_features(model, X_train, y_train, device=device)
        feat_test = _extract_shadow_features(model, X_test, y_test, device=device)
        X_target = np.vstack([feat_train, feat_test])
        shadow_probs = shadow_attack_model.predict_proba(X_target)[:, 1]
        shadow_auc = float(roc_auc_score(all_labels, shadow_probs))

    return {
        "mia_auc": mia_auc,
        "mia_auc_ci_low": ci_low,
        "mia_auc_ci_high": ci_high,
        "mia_accuracy": float(np.mean(fold_accs)),
        "mia_shadow_auc": shadow_auc,
        "mean_train_loss": float(np.mean(train_losses)),
        "mean_test_loss": float(np.mean(test_losses)),
    }
