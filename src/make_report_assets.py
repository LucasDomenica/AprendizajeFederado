"""Genera tablas, figuras y secciones del informe enteramente desde los CSV y config.yaml."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.run_experiments import ProjectConfig, load_config


MODEL_LABELS = {
    "logreg": "Regresión Logística",
    "mlp": "MLP (30-32-16-1)",
}

PARTITION_LABELS = {
    "centralized": "Centralizado",
    "iid": "IID",
    "non_iid": "No-IID",
}


def _fmt_mean_std(mean_val: float, std_val: float, decimals: int = 4) -> str:
    if np.isinf(mean_val):
        return "∞"
    if np.isnan(mean_val):
        return "N/A"
    return f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"


def _fmt_ci(low_val: float, high_val: float, decimals: int = 4) -> str:
    if np.isnan(low_val) or np.isnan(high_val):
        return "N/A"
    return f"[{low_val:.{decimals}f}, {high_val:.{decimals}f}]"


def _escape_latex_text(text: str) -> str:
    return (
        str(text)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("±", r"$\pm$")
        .replace("∞", r"$\infty$")
        .replace("ε", r"$\varepsilon$")
        .replace("α", r"$\alpha$")
        .replace("σ", r"$\sigma$")
        .replace("δ", r"$\delta$")
    )


def _format_df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """Convierte un DataFrame formateado en tabla LaTeX autocontenida."""
    escaped_cols = [_escape_latex_text(col) for col in df.columns]
    col_spec = "l" * min(3, len(df.columns)) + "c" * max(0, len(df.columns) - 3)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{_escape_latex_text(caption)}}}",
        f"\\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\hline",
        " & ".join(escaped_cols) + r" \\",
        r"\hline",
    ]
    for _, row in df.iterrows():
        cells = [_escape_latex_text(val) for val in row.tolist()]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def _save_table_all_formats(
    df: pd.DataFrame,
    out_dir: Path,
    stem: str,
    caption: str,
    label: str,
) -> None:
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    md_text = _df_to_markdown(df)
    (out_dir / f"{stem}.md").write_text(md_text + "\n", encoding="utf-8")
    tex_text = _format_df_to_latex(df, caption=caption, label=label)
    (out_dir / f"{stem}.tex").write_text(tex_text, encoding="utf-8")


def _select_representative_epsilons(eps_values: list[float]) -> list[float]:
    """Selecciona 3 presupuestos representativos (bajo, medio, alto) desde config.yaml."""
    sorted_eps = sorted(float(e) for e in eps_values)
    if len(sorted_eps) <= 3:
        return sorted_eps
    idx_low = 1 if len(sorted_eps) >= 4 else 0
    idx_mid = len(sorted_eps) // 2
    idx_high = len(sorted_eps) - 2 if len(sorted_eps) >= 4 else len(sorted_eps) - 1
    chosen = []
    for idx in (idx_low, idx_mid, idx_high):
        val = sorted_eps[idx]
        if val not in chosen:
            chosen.append(val)
    return chosen


def _partition_label(partition: str, dirichlet_alpha: float) -> str:
    if partition == "non_iid":
        return f"No-IID (Dirichlet α={dirichlet_alpha:g})"
    return PARTITION_LABELS.get(partition, partition)


def build_table1(summary_df: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    """Tabla 1: comparación Centralizado vs. FedAvg vs. FedAvg+DP con errores medios en test."""
    keep_eps = _select_representative_epsilons(list(cfg.privacy.target_epsilons))
    rows: list[dict[str, str]] = []

    for _, r in summary_df.iterrows():
        scheme = str(r["scheme"])
        target_eps = float(r["target_epsilon"])
        if scheme == "fedavg_dp" and not any(
            math.isclose(target_eps, e, rel_tol=1e-9, abs_tol=1e-9) for e in keep_eps
        ):
            continue

        if scheme == "centralized":
            config_label = "Centralizado"
        elif scheme == "fedavg":
            config_label = "FedAvg (sin DP)"
        else:
            config_label = f"FedAvg + DP-SGD (ε_obj={target_eps:g})"

        acc_mean = float(r["accuracy_mean"])
        n_test = float(r["n_test"]) if "n_test" in r else float("nan")
        n_errors_str = (
            f"{(1.0 - acc_mean) * n_test:.2f}" if not np.isnan(n_test) else "N/A"
        )

        rows.append(
            {
                "Modelo": MODEL_LABELS.get(str(r["model"]), str(r["model"])),
                "Esquema": config_label,
                "Partición": _partition_label(
                    str(r["partition"]), cfg.federated.dirichlet_alpha
                ),
                "ε real": _fmt_mean_std(
                    float(r["epsilon_achieved_mean"]), float(r["epsilon_achieved_std"]), 3
                ),
                "Accuracy": _fmt_mean_std(
                    acc_mean, float(r["accuracy_std"]), 4
                ),
                "n errores test (media)": n_errors_str,
                "F1 (binario)": _fmt_mean_std(
                    float(r["f1_binary_mean"]), float(r["f1_binary_std"]), 4
                ),
                "F1 (macro)": _fmt_mean_std(
                    float(r["f1_macro_mean"]), float(r["f1_macro_std"]), 4
                ),
                "ROC-AUC": _fmt_mean_std(
                    float(r["roc_auc_mean"]), float(r["roc_auc_std"]), 4
                ),
                "Pérdida test": _fmt_mean_std(
                    float(r["loss_mean"]), float(r["loss_std"]), 4
                ),
            }
        )

    return pd.DataFrame(rows)


def build_table2(summary_df: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    """Tabla 2: efecto completo de ε en utilidad y MIA (con IC bootstrap y distinguibilidad)."""
    fed_df = summary_df[summary_df["scheme"].isin(["fedavg", "fedavg_dp"])].copy()
    fed_df = fed_df.sort_values(
        by=["model", "partition", "target_epsilon"],
        ascending=[True, True, True],
    )

    rows: list[dict[str, str]] = []
    for _, r in fed_df.iterrows():
        target_eps = float(r["target_epsilon"])
        eps_obj_str = "∞ (sin DP)" if np.isinf(target_eps) else f"{target_eps:g}"
        sigma_val = float(r["noise_multiplier_mean"])
        sigma_str = "0.000" if sigma_val == 0.0 else f"{sigma_val:.3f}"

        ci_lo = float(r["mia_auc_ci_low_mean"])
        ci_hi = float(r["mia_auc_ci_high_mean"])
        excludes_half = (ci_lo > 0.5) or (ci_hi < 0.5)
        dist_str = "Sí" if excludes_half else "No"

        rows.append(
            {
                "Modelo": MODEL_LABELS.get(str(r["model"]), str(r["model"])),
                "Partición": _partition_label(
                    str(r["partition"]), cfg.federated.dirichlet_alpha
                ),
                "ε objetivo": eps_obj_str,
                "ε real": _fmt_mean_std(
                    float(r["epsilon_achieved_mean"]), float(r["epsilon_achieved_std"]), 3
                ),
                "σ medio": sigma_str,
                "Accuracy": _fmt_mean_std(
                    float(r["accuracy_mean"]), float(r["accuracy_std"]), 4
                ),
                "F1 (binario)": _fmt_mean_std(
                    float(r["f1_binary_mean"]), float(r["f1_binary_std"]), 4
                ),
                "ROC-AUC": _fmt_mean_std(
                    float(r["roc_auc_mean"]), float(r["roc_auc_std"]), 4
                ),
                "MIA AUC": _fmt_mean_std(
                    float(r["mia_auc_mean"]), float(r["mia_auc_std"]), 4
                ),
                "MIA IC95% (boot.)": _fmt_ci(ci_lo, ci_hi, 4),
                "Distinguible del azar": dist_str,
                "MIA Shadow AUC": _fmt_mean_std(
                    float(r["mia_shadow_auc_mean"]),
                    float(r["mia_shadow_auc_std"]),
                    4,
                ),
                "MIA Acc": _fmt_mean_std(
                    float(r["mia_accuracy_mean"]), float(r["mia_accuracy_std"]), 4
                ),
            }
        )

    return pd.DataFrame(rows)


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _apply_data_ylim(ax: plt.Axes, values_min: list[float], values_max: list[float]) -> None:
    lo = float(min(values_min))
    hi = float(max(values_max))
    span = hi - lo
    margin = max(0.005, 0.08 * span)
    ax.set_ylim(lo - margin, hi + margin)


def plot_figure1_round_curves(
    raw_df: pd.DataFrame,
    out_dir: Path,
    cfg: ProjectConfig,
) -> None:
    """Figura 1: curvas de pérdida y accuracy en test por ronda con bandas ±1 DE."""
    rep_eps = sorted(_select_representative_epsilons(list(cfg.privacy.target_epsilons)), reverse=True)
    eps_colors = ["#2ca02c", "#ff7f0e", "#d62728"]
    models = [m for m in cfg.models if m in raw_df["model"].unique()]
    if not models:
        return

    n_seeds = int(raw_df["seed"].nunique())
    eval_step = cfg.training.centralized_epochs // cfg.training.num_rounds

    for partition_mode in cfg.federated.partitions:
        suffix = "" if partition_mode == "iid" else f"_{partition_mode}"
        title_tag = _partition_label(partition_mode, cfg.federated.dirichlet_alpha)

        fig, axes = plt.subplots(
            len(models), 2, figsize=(13, 4.8 * len(models)), squeeze=False
        )

        curve_specs: list[tuple[str, str, float, str, str, str]] = [
            ("centralized", "centralized", np.inf, "Centralizado", "#111111", "--"),
            ("fedavg", partition_mode, np.inf, f"FedAvg {title_tag} (sin DP)", "#1f77b4", "-"),
        ]
        for idx, eps_val in enumerate(rep_eps):
            curve_specs.append(
                (
                    "fedavg_dp",
                    partition_mode,
                    eps_val,
                    f"FedAvg + DP (ε={eps_val:g})",
                    eps_colors[idx % len(eps_colors)],
                    "-",
                )
            )

        for row_idx, model_name in enumerate(models):
            for col_idx, (metric, ylabel) in enumerate(
                [("loss", "Pérdida BCE en test"), ("accuracy", "Accuracy en test (proporción)")]
            ):
                ax = axes[row_idx, col_idx]
                y_lows: list[float] = []
                y_highs: list[float] = []
                for scheme, part, eps_val, label, color, ls in curve_specs:
                    if np.isinf(eps_val):
                        sub = raw_df[
                            (raw_df["model"] == model_name)
                            & (raw_df["scheme"] == scheme)
                            & (raw_df["partition"] == part)
                        ]
                    else:
                        sub = raw_df[
                            (raw_df["model"] == model_name)
                            & (raw_df["scheme"] == scheme)
                            & (raw_df["partition"] == part)
                            & (np.isclose(raw_df["target_epsilon"], eps_val))
                        ]
                    if sub.empty:
                        continue
                    grouped = sub.groupby("round")[metric].agg(["mean", "std"]).reset_index()
                    rounds = grouped["round"].to_numpy()
                    mean_vals = grouped["mean"].to_numpy()
                    std_vals = grouped["std"].fillna(0.0).to_numpy()

                    y_lows.append(float(np.min(mean_vals - std_vals)))
                    y_highs.append(float(np.max(mean_vals + std_vals)))

                    ax.plot(rounds, mean_vals, label=label, color=color, linestyle=ls, linewidth=2.0)
                    ax.fill_between(
                        rounds,
                        mean_vals - std_vals,
                        mean_vals + std_vals,
                        color=color,
                        alpha=0.14,
                    )

                if y_lows and y_highs:
                    _apply_data_ylim(ax, y_lows, y_highs)
                ax.set_xlabel(f"Ronda de comunicación federada (épocas eq. cada {eval_step})")
                ax.set_ylabel(ylabel)
                ax.set_title(f"{MODEL_LABELS.get(model_name, model_name)} — {ylabel} ({title_tag})")
                ax.grid(True, linestyle=":", alpha=0.5)
                ax.legend(fontsize=8.5, loc="best")

        fig.suptitle(
            f"Evolución por ronda en conjunto de test ({title_tag}, media ± 1 DE sobre {n_seeds} semillas)",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        _save_figure(fig, out_dir, f"fig1_curvas_ronda{suffix}")


def plot_figure2_privacy_utility(
    summary_df: pd.DataFrame,
    out_dir: Path,
    cfg: ProjectConfig,
) -> None:
    """Figura 2: compromiso privacidad-utilidad (ε en escala log vs. Accuracy y F1)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    eps_ticks = sorted(float(e) for e in cfg.privacy.target_epsilons)
    colors = {"logreg": "#1f77b4", "mlp": "#d62728"}
    markers = {("logreg", "iid"): "o", ("logreg", "non_iid"): "s", ("mlp", "iid"): "^", ("mlp", "non_iid"): "D"}
    linestyles = {"iid": "-", "non_iid": "--"}

    for col_idx, (metric_prefix, ylabel, title) in enumerate(
        [
            ("accuracy", "Accuracy en test (proporción)", "Exactitud vs. Presupuesto de Privacidad (ε)"),
            ("f1_binary", "F1-score binario en test", "F1-score vs. Presupuesto de Privacidad (ε)"),
        ]
    ):
        ax = axes[col_idx]
        y_lows: list[float] = []
        y_highs: list[float] = []

        for model_name in cfg.models:
            color = colors.get(model_name, "#333333")
            for part in cfg.federated.partitions:
                sub_dp = summary_df[
                    (summary_df["model"] == model_name)
                    & (summary_df["partition"] == part)
                    & (summary_df["scheme"] == "fedavg_dp")
                ].sort_values("epsilon_achieved_mean")
                if not sub_dp.empty:
                    x_vals = sub_dp["epsilon_achieved_mean"].to_numpy()
                    y_vals = sub_dp[f"{metric_prefix}_mean"].to_numpy()
                    y_err = sub_dp[f"{metric_prefix}_std"].to_numpy()

                    y_lows.append(float(np.min(y_vals - y_err)))
                    y_highs.append(float(np.max(y_vals + y_err)))

                    ax.errorbar(
                        x_vals,
                        y_vals,
                        yerr=y_err,
                        label=f"{MODEL_LABELS.get(model_name, model_name)} ({_partition_label(part, cfg.federated.dirichlet_alpha)})",
                        color=color,
                        marker=markers.get((model_name, part), "o"),
                        linestyle=linestyles.get(part, "-"),
                        linewidth=1.9,
                        capsize=4,
                    )

                sub_nodp = summary_df[
                    (summary_df["model"] == model_name)
                    & (summary_df["partition"] == part)
                    & (summary_df["scheme"] == "fedavg")
                ]
                if not sub_nodp.empty and part == cfg.federated.partitions[0]:
                    ref_val = float(sub_nodp.iloc[0][f"{metric_prefix}_mean"])
                    y_lows.append(ref_val)
                    y_highs.append(ref_val)
                    ax.axhline(
                        ref_val,
                        color=color,
                        linestyle=":",
                        alpha=0.65,
                        label=f"{MODEL_LABELS.get(model_name, model_name)} FedAvg sin DP (ε=∞)",
                    )

        if y_lows and y_highs:
            _apply_data_ylim(ax, y_lows, y_highs)

        ax.set_xscale("log")
        ax.set_xticks(eps_ticks)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel(f"Privacidad diferencial real alcanzada (ε, δ = {cfg.privacy.delta:g}, escala log)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.8, loc="lower right")

    fig.suptitle(
        "Compromiso privacidad-utilidad en Breast Cancer Wisconsin (media ± 1 DE)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, out_dir, "fig2_privacidad_utilidad")


def plot_figure3_mia_vs_epsilon(
    summary_df: pd.DataFrame,
    out_dir: Path,
    cfg: ProjectConfig,
) -> None:
    """Figura 3: AUC y exactitud del ataque MIA vs. ε con línea de 0.5 siempre visible."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    eps_ticks = sorted(float(e) for e in cfg.privacy.target_epsilons)
    colors = {"logreg": "#1f77b4", "mlp": "#d62728"}
    markers = {("logreg", "iid"): "o", ("logreg", "non_iid"): "s", ("mlp", "iid"): "^", ("mlp", "non_iid"): "D"}
    linestyles = {"iid": "-", "non_iid": "--"}

    for col_idx, (metric_prefix, ylabel, title) in enumerate(
        [
            ("mia_auc", "AUC del ataque MIA por pérdida (ROC-AUC)", "AUC de Inferencia de Pertenencia vs. ε"),
            ("mia_accuracy", "Exactitud balanceada MIA (5-fold CV)", "Exactitud del Ataque MIA vs. ε"),
        ]
    ):
        ax = axes[col_idx]
        y_lows: list[float] = [0.5]
        y_highs: list[float] = [0.5]
        ax.axhline(0.5, color="#333333", linestyle="-.", linewidth=1.3, label="Azar aleatorio (0.50)")

        for model_name in cfg.models:
            color = colors.get(model_name, "#333333")
            for part in cfg.federated.partitions:
                sub_dp = summary_df[
                    (summary_df["model"] == model_name)
                    & (summary_df["partition"] == part)
                    & (summary_df["scheme"] == "fedavg_dp")
                ].sort_values("epsilon_achieved_mean")
                if not sub_dp.empty:
                    x_vals = sub_dp["epsilon_achieved_mean"].to_numpy()
                    y_vals = sub_dp[f"{metric_prefix}_mean"].to_numpy()
                    y_err = sub_dp[f"{metric_prefix}_std"].to_numpy()

                    y_lows.append(float(np.min(y_vals - y_err)))
                    y_highs.append(float(np.max(y_vals + y_err)))

                    ax.errorbar(
                        x_vals,
                        y_vals,
                        yerr=y_err,
                        label=f"{MODEL_LABELS.get(model_name, model_name)} ({_partition_label(part, cfg.federated.dirichlet_alpha)})",
                        color=color,
                        marker=markers.get((model_name, part), "o"),
                        linestyle=linestyles.get(part, "-"),
                        linewidth=1.9,
                        capsize=4,
                    )

                sub_cent = summary_df[
                    (summary_df["model"] == model_name)
                    & (summary_df["scheme"] == "centralized")
                ]
                if not sub_cent.empty and part == cfg.federated.partitions[0]:
                    ref_val = float(sub_cent.iloc[0][f"{metric_prefix}_mean"])
                    y_lows.append(ref_val)
                    y_highs.append(ref_val)
                    ax.axhline(
                        ref_val,
                        color=color,
                        linestyle=":",
                        alpha=0.7,
                        label=f"{MODEL_LABELS.get(model_name, model_name)} Centralizado (ε=∞)",
                    )

        _apply_data_ylim(ax, y_lows, y_highs)
        ax.set_xscale("log")
        ax.set_xticks(eps_ticks)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel(f"Privacidad diferencial real alcanzada (ε, δ = {cfg.privacy.delta:g}, escala log)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=3,
        fontsize=8.2,
        frameon=True,
    )
    fig.suptitle(
        "Evaluación del ataque de inferencia de pertenencia por umbral de pérdida (media ± 1 DE)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.95))
    _save_figure(fig, out_dir, "fig3_mia_vs_epsilon")


def _lookup_row(
    summary_df: pd.DataFrame,
    model: str,
    scheme: str,
    partition: str,
    target_epsilon: float | None = None,
) -> pd.Series:
    mask = (
        (summary_df["model"] == model)
        & (summary_df["scheme"] == scheme)
        & (summary_df["partition"] == partition)
    )
    if target_epsilon is not None:
        if np.isinf(target_epsilon):
            mask &= np.isinf(summary_df["target_epsilon"])
        else:
            mask &= np.isclose(summary_df["target_epsilon"], target_epsilon)
    sub = summary_df[mask]
    if sub.empty:
        raise KeyError(
            f"Fila no encontrada en resumen.csv: {model}, {scheme}, {partition}, {target_epsilon}"
        )
    return sub.iloc[0]


def _ci95_from_row(row: pd.Series, metric_prefix: str) -> tuple[float, float]:
    mean_v = float(row[f"{metric_prefix}_mean"])
    std_v = float(row[f"{metric_prefix}_std"])
    n = max(1, int(row["n_seeds"]))
    half_width = 1.96 * std_v / math.sqrt(n)
    return mean_v - half_width, mean_v + half_width


def _intervals_overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return max(a[0], b[0]) <= min(a[1], b[1])


def _compare_means_2sd(
    mean_a: float,
    std_a: float,
    mean_b: float,
    std_b: float,
    label_a: str,
    label_b: str,
    higher_is_better: bool = True,
) -> tuple[str, bool]:
    """Compara dos medias exigiendo |Δ| > 2 * DE combinada = 2 * sqrt(std_a^2 + std_b^2)."""
    diff = mean_a - mean_b
    combined_sd = math.sqrt(std_a ** 2 + std_b ** 2)
    threshold = 2.0 * combined_sd
    if abs(diff) > threshold:
        a_better = (diff > 0.0 and higher_is_better) or (diff < 0.0 and not higher_is_better)
        winner, loser = (label_a, label_b) if a_better else (label_b, label_a)
        return (
            f"{winner} supera a {loser} (|Δ|={abs(diff):.4f} > 2·DE_comb={threshold:.4f})",
            True,
        )
    return (
        f"sin diferencia concluyente entre {label_a} y {label_b} "
        f"(|Δ|={abs(diff):.4f} ≤ 2·DE_comb={threshold:.4f})",
        False,
    )


def _mia_random_status(row: pd.Series) -> dict[str, float | bool]:
    mean_auc = float(row["mia_auc_mean"])
    std_auc = float(row["mia_auc_std"])
    n = max(1, int(row["n_seeds"]))
    se = std_auc / math.sqrt(n)
    within_se = abs(mean_auc - 0.5) <= 2.0 * se

    ci_lo = float(row["mia_auc_ci_low_mean"])
    ci_hi = float(row["mia_auc_ci_high_mean"])
    ci_excludes_half = (ci_lo > 0.5) or (ci_hi < 0.5)
    distinguishable = (not within_se) and ci_excludes_half

    return {
        "mean_auc": mean_auc,
        "se": se,
        "within_se": within_se,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "ci_excludes_half": ci_excludes_half,
        "distinguishable": distinguishable,
    }


def generate_report_sections(
    results_dir: Path,
    docs_dir: Path,
    table1_df: pd.DataFrame,
    table2_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    cfg: ProjectConfig,
) -> Path:
    """Genera ``docs/secciones_informe.md`` con texto y conclusiones calculadas desde los CSV."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    out_path = docs_dir / "secciones_informe.md"

    env_file = results_dir / "entorno.txt"
    env_text = env_file.read_text(encoding="utf-8").strip() if env_file.exists() else "No registrado"

    eps_sorted = sorted(float(e) for e in cfg.privacy.target_epsilons)
    eps_min = eps_sorted[0]
    eps_mid = eps_sorted[len(eps_sorted) // 2]
    eps_max = eps_sorted[-1]
    rep_eps = _select_representative_epsilons(eps_sorted)
    rep_eps_str = ", ".join(f"{e:g}" for e in rep_eps)
    all_eps_str = ", ".join(f"{e:g}" for e in eps_sorted)

    n_seeds = int(raw_df["seed"].nunique())
    n_distinct_splits = (
        int(raw_df["split_seed"].nunique()) if "split_seed" in raw_df.columns else 1
    )
    seeds_vals = sorted(int(s) for s in raw_df["seed"].unique())
    seeds_str = ", ".join(str(s) for s in seeds_vals)

    n_train = int(summary_df["n_train"].iloc[0]) if "n_train" in summary_df.columns else 0
    n_test = int(summary_df["n_test"].iloc[0]) if "n_test" in summary_df.columns else 0
    n_total = n_train + n_test

    if n_distinct_splits == n_seeds and n_distinct_splits > 1:
        split_regime_sentence = (
            f"Se ejecutaron **{n_seeds} repeticiones** con semillas distintas (`{seeds_str}`), "
            f"utilizando un split estratificado 80/20 distinto en cada repetición (`{n_distinct_splits}` splits distintos)."
        )
    elif n_distinct_splits == 1:
        split_regime_sentence = (
            f"Se ejecutaron **{n_seeds} repeticiones** con semillas distintas (`{seeds_str}`) "
            f"sobre un split estratificado fijo (`{n_distinct_splits}` único split)."
        )
    else:
        split_regime_sentence = (
            f"Se ejecutaron **{n_seeds} repeticiones** con semillas distintas (`{seeds_str}`) "
            f"abarcando `{n_distinct_splits}` splits estratificados distintos."
        )

    # 1. Verificación programática del presupuesto de privacidad
    dp_rows = summary_df[summary_df["dp_enabled"] == True]  # noqa: E712
    exceeded = dp_rows[dp_rows["epsilon_achieved_mean"] > dp_rows["target_epsilon"] + 1e-6]
    if exceeded.empty:
        budget_sentence = (
            f"La verificación programática sobre `resumen.csv` confirma que en las "
            f"{len(dp_rows)} configuraciones DP-SGD se cumplió $\\varepsilon_{{\\text{{real}}}} \\le \\varepsilon_{{\\text{{objetivo}}}}$ "
            f"(tolerancia $10^{{-6}}$, $\\delta = {cfg.privacy.delta:g}$)."
        )
    else:
        bad_ids = ", ".join(exceeded["config_id"].astype(str).tolist())
        budget_sentence = (
            f"La verificación programática detectó {len(exceeded)} configuraciones donde "
            f"$\\varepsilon_{{\\text{{real}}}}$ superó $\\varepsilon_{{\\text{{objetivo}}}}$: {bad_ids}."
        )

    # 2. Comparación programática Centralizado vs. FedAvg (sin DP) con IC 95% y criterio 2·DE_comb
    fed_vs_cent_bullets: list[str] = []
    for model_name in cfg.models:
        m_label = MODEL_LABELS.get(model_name, model_name)
        cent_row = _lookup_row(summary_df, model_name, "centralized", "centralized")
        cent_ci = _ci95_from_row(cent_row, "accuracy")
        for part in cfg.federated.partitions:
            p_label = _partition_label(part, cfg.federated.dirichlet_alpha)
            fed_row = _lookup_row(summary_df, model_name, "fedavg", part)
            fed_ci = _ci95_from_row(fed_row, "accuracy")
            diff = float(fed_row["accuracy_mean"]) - float(cent_row["accuracy_mean"])
            overlaps = _intervals_overlap(cent_ci, fed_ci)
            overlap_txt = (
                "sus intervalos de confianza al 95 % se solapan"
                if overlaps
                else "sus intervalos de confianza al 95 % no se solapan"
            )
            verdict_2sd, _ = _compare_means_2sd(
                float(fed_row["accuracy_mean"]),
                float(fed_row["accuracy_std"]),
                float(cent_row["accuracy_mean"]),
                float(cent_row["accuracy_std"]),
                f"FedAvg ({p_label})",
                "Centralizado",
                higher_is_better=True,
            )
            fed_vs_cent_bullets.append(
                f"   - **{m_label} ({p_label}):** FedAvg sin DP obtuvo `{fed_row['accuracy_mean']:.4f} ± {fed_row['accuracy_std']:.4f}` "
                f"(IC 95 % `[{fed_ci[0]:.4f}, {fed_ci[1]:.4f}]`) frente a `{cent_row['accuracy_mean']:.4f} ± {cent_row['accuracy_std']:.4f}` "
                f"(IC 95 % `[{cent_ci[0]:.4f}, {cent_ci[1]:.4f}]`) en centralizado; diferencia `{diff:+.4f}` (`{diff*100:+.2f}` pp), "
                f"{overlap_txt}; criterio $2\\cdot\\text{{DE}}_{{\\text{{comb}}}}$: {verdict_2sd}."
            )
    fed_vs_cent_block = "\n".join(fed_vs_cent_bullets)

    # 3. Compromiso privacidad-utilidad con criterio 2·DE_comb
    priv_util_bullets: list[str] = []
    for model_name in cfg.models:
        m_label = MODEL_LABELS.get(model_name, model_name)
        for part in cfg.federated.partitions:
            p_label = _partition_label(part, cfg.federated.dirichlet_alpha)
            nodp_row = _lookup_row(summary_df, model_name, "fedavg", part)
            r_min = _lookup_row(summary_df, model_name, "fedavg_dp", part, eps_min)
            r_mid = _lookup_row(summary_df, model_name, "fedavg_dp", part, eps_mid)
            r_max = _lookup_row(summary_df, model_name, "fedavg_dp", part, eps_max)

            verdict_min, _ = _compare_means_2sd(
                float(nodp_row["accuracy_mean"]),
                float(nodp_row["accuracy_std"]),
                float(r_min["accuracy_mean"]),
                float(r_min["accuracy_std"]),
                "FedAvg sin DP",
                f"DP ε={eps_min:g}",
                higher_is_better=True,
            )
            verdict_max, _ = _compare_means_2sd(
                float(nodp_row["accuracy_mean"]),
                float(nodp_row["accuracy_std"]),
                float(r_max["accuracy_mean"]),
                float(r_max["accuracy_std"]),
                "FedAvg sin DP",
                f"DP ε={eps_max:g}",
                higher_is_better=True,
            )
            priv_util_bullets.append(
                f"   - **{m_label} ({p_label}):** en $\\varepsilon={eps_min:g}$ ($\\sigma={r_min['noise_multiplier_mean']:.3f}$) "
                f"exactitud `{r_min['accuracy_mean']:.4f} ± {r_min['accuracy_std']:.4f}` ({verdict_min}); "
                f"en $\\varepsilon={eps_mid:g}$ ($\\sigma={r_mid['noise_multiplier_mean']:.3f}$) `{r_mid['accuracy_mean']:.4f} ± {r_mid['accuracy_std']:.4f}`; "
                f"y en $\\varepsilon={eps_max:g}$ ($\\sigma={r_max['noise_multiplier_mean']:.3f}$) `{r_max['accuracy_mean']:.4f} ± {r_max['accuracy_std']:.4f}` ({verdict_max})."
            )

    if len(cfg.models) >= 2:
        for part in cfg.federated.partitions:
            p_label = _partition_label(part, cfg.federated.dirichlet_alpha)
            r_a = _lookup_row(summary_df, cfg.models[0], "fedavg_dp", part, eps_min)
            r_b = _lookup_row(summary_df, cfg.models[1], "fedavg_dp", part, eps_min)
            nodp_a = _lookup_row(summary_df, cfg.models[0], "fedavg", part)
            nodp_b = _lookup_row(summary_df, cfg.models[1], "fedavg", part)
            drop_a = float(nodp_a["accuracy_mean"]) - float(r_a["accuracy_mean"])
            std_drop_a = math.sqrt(float(nodp_a["accuracy_std"]) ** 2 + float(r_a["accuracy_std"]) ** 2)
            drop_b = float(nodp_b["accuracy_mean"]) - float(r_b["accuracy_mean"])
            std_drop_b = math.sqrt(float(nodp_b["accuracy_std"]) ** 2 + float(r_b["accuracy_std"]) ** 2)
            m0_lbl = MODEL_LABELS.get(cfg.models[0], cfg.models[0])
            m1_lbl = MODEL_LABELS.get(cfg.models[1], cfg.models[1])
            verdict_arch, _ = _compare_means_2sd(
                drop_a,
                std_drop_a,
                drop_b,
                std_drop_b,
                f"degradación {m0_lbl}",
                f"degradación {m1_lbl}",
                higher_is_better=False,
            )
            priv_util_bullets.append(
                f"   - **Comparación de degradación entre arquitecturas ({p_label}, $\\varepsilon={eps_min:g}$):** "
                f"{m0_lbl} cayó `{drop_a:.4f}` y {m1_lbl} cayó `{drop_b:.4f}` respecto a su línea base sin DP: {verdict_arch}."
            )
    priv_util_block = "\n".join(priv_util_bullets)

    # 4. Comparación IID vs No-IID con criterio 2·DE_comb
    hetero_bullets: list[str] = []
    if "iid" in cfg.federated.partitions and "non_iid" in cfg.federated.partitions:
        for model_name in cfg.models:
            m_label = MODEL_LABELS.get(model_name, model_name)
            iid_nodp = _lookup_row(summary_df, model_name, "fedavg", "iid")
            niid_nodp = _lookup_row(summary_df, model_name, "fedavg", "non_iid")
            verdict_nodp, _ = _compare_means_2sd(
                float(iid_nodp["accuracy_mean"]),
                float(iid_nodp["accuracy_std"]),
                float(niid_nodp["accuracy_mean"]),
                float(niid_nodp["accuracy_std"]),
                "IID (sin DP)",
                "No-IID (sin DP)",
                higher_is_better=True,
            )
            iid_min = _lookup_row(summary_df, model_name, "fedavg_dp", "iid", eps_min)
            niid_min = _lookup_row(summary_df, model_name, "fedavg_dp", "non_iid", eps_min)
            verdict_min_part, _ = _compare_means_2sd(
                float(iid_min["accuracy_mean"]),
                float(iid_min["accuracy_std"]),
                float(niid_min["accuracy_mean"]),
                float(niid_min["accuracy_std"]),
                f"IID (ε={eps_min:g})",
                f"No-IID (ε={eps_min:g})",
                higher_is_better=True,
            )
            hetero_bullets.append(
                f"   - **{m_label}:** sin DP -> {verdict_nodp}. "
                f"En $\\varepsilon={eps_min:g}$, No-IID requirió $\\sigma={niid_min['noise_multiplier_mean']:.3f}$ "
                f"frente a $\\sigma={iid_min['noise_multiplier_mean']:.3f}$ en IID -> {verdict_min_part}."
            )
    hetero_block = "\n".join(hetero_bullets) if hetero_bullets else "   - Solo se ejecutó un esquema de partición."

    # 5. Rango real de MIA AUC, distinguibilidad y conclusión sobre DP
    mia_min_idx = int(summary_df["mia_auc_mean"].idxmin())
    mia_max_idx = int(summary_df["mia_auc_mean"].idxmax())
    mia_min_row = summary_df.loc[mia_min_idx]
    mia_max_row = summary_df.loc[mia_max_idx]

    shadow_min_val = float(summary_df["mia_shadow_auc_mean"].min())
    shadow_max_val = float(summary_df["mia_shadow_auc_mean"].max())

    indist_se_count = 0
    boot_indist_count = 0
    for _, row in summary_df.iterrows():
        st = _mia_random_status(row)
        if st["within_se"]:
            indist_se_count += 1
        if not st["ci_excludes_half"]:
            boot_indist_count += 1

    nodp_rows = summary_df[summary_df["dp_enabled"] == False]  # noqa: E712
    any_nodp_distinguishable = any(
        bool(_mia_random_status(r)["distinguishable"])
        for _, r in nodp_rows.iterrows()
    )

    if not any_nodp_distinguishable:
        dp_mia_verdict_sentence = (
            "**Conclusión metodológica sobre MIA y DP:** dado que el AUC de los modelos sin privacidad "
            "diferencial (`centralized` y `fedavg` con $\\varepsilon = \\infty$) NO es distinguible de `0.5` "
            "(sus intervalos incluyen `0.5` y/o permanecen dentro de $0.5 \\pm 2\\cdot\\text{EE}$), "
            "**el experimento no permite concluir una reducción de fuga de membresía por DP-SGD**."
        )
    else:
        dp_mia_verdict_sentence = (
            "**Conclusión metodológica sobre MIA y DP:** al menos una línea base sin DP supera el umbral "
            "de distinguibilidad respecto a `0.5`; las comparaciones por modelo detallan si DP-SGD produce "
            "una diferencia mayor a $2\\cdot\\text{DE}_{\\text{comb}}$."
        )

    mia_detail_bullets: list[str] = []
    for model_name in cfg.models:
        m_label = MODEL_LABELS.get(model_name, model_name)
        key_rows = [("Centralizado", _lookup_row(summary_df, model_name, "centralized", "centralized"))]
        for part in cfg.federated.partitions:
            p_short = PARTITION_LABELS.get(part, part)
            key_rows.append((f"FedAvg {p_short} (ε=∞)", _lookup_row(summary_df, model_name, "fedavg", part)))
            key_rows.append((f"DP {p_short} (ε={eps_min:g})", _lookup_row(summary_df, model_name, "fedavg_dp", part, eps_min)))
            key_rows.append((f"DP {p_short} (ε={eps_max:g})", _lookup_row(summary_df, model_name, "fedavg_dp", part, eps_max)))

        for label_cfg, row in key_rows:
            st = _mia_random_status(row)
            se_msg = (
                "NO es distinguible del azar por $0.5 \\pm 2\\cdot\\text{EE}$"
                if st["within_se"]
                else "supera $0.5 \\pm 2\\cdot\\text{EE}$"
            )
            boot_msg = (
                "IC 95% bootstrap excluye 0.5"
                if st["ci_excludes_half"]
                else "IC 95% bootstrap incluye 0.5 (no distinguible del azar)"
            )
            mia_detail_bullets.append(
                f"   - **{m_label} — {label_cfg}:** `MIA AUC = {st['mean_auc']:.4f} ± {row['mia_auc_std']:.4f}` "
                f"(`EE = {st['se']:.4f}`, IC95% boot. `[{st['ci_lo']:.4f}, {st['ci_hi']:.4f}]`, "
                f"`Shadow AUC = {row['mia_shadow_auc_mean']:.4f}`): {se_msg}; {boot_msg}."
            )
    mia_detail_block = "\n".join(mia_detail_bullets)

    # 6. Conclusiones calculadas dinámicamente
    best_dp_acc_per_model: list[str] = []
    for model_name in cfg.models:
        m_label = MODEL_LABELS.get(model_name, model_name)
        sub_dp_m = summary_df[(summary_df["model"] == model_name) & (summary_df["dp_enabled"] == True)]  # noqa: E712
        best_row = sub_dp_m.loc[int(sub_dp_m["accuracy_mean"].idxmax())]
        worst_row = sub_dp_m.loc[int(sub_dp_m["accuracy_mean"].idxmin())]
        best_dp_acc_per_model.append(
            f"{m_label} registró exactitudes entre `{worst_row['accuracy_mean']:.4f} ± {worst_row['accuracy_std']:.4f}` "
            f"(`{worst_row['partition']}`, $\\varepsilon={worst_row['target_epsilon']:g}$) y "
            f"`{best_row['accuracy_mean']:.4f} ± {best_row['accuracy_std']:.4f}` "
            f"(`{best_row['partition']}`, $\\varepsilon={best_row['target_epsilon']:g}$)"
        )
    dp_range_sentence = "; ".join(best_dp_acc_per_model)

    mia_summary_conclusion = (
        f"El `MIA AUC` observado sobre las {len(summary_df)} configuraciones abarcó desde "
        f"`{mia_min_row['mia_auc_mean']:.4f}` (`{mia_min_row['config_id']}`) hasta "
        f"`{mia_max_row['mia_auc_mean']:.4f}` (`{mia_max_row['config_id']}`); "
        f"`{indist_se_count}` de `{len(summary_df)}` configuraciones quedaron dentro de $0.5 \\pm 2\\cdot\\text{{EE}}$ "
        f"y en `{boot_indist_count}` de `{len(summary_df)}` el IC 95 % bootstrap incluyó `0.5`. "
        + (
            "Al no ser distinguibles de 0.5 los modelos sin DP, el experimento no permite concluir reducción por DP."
            if not any_nodp_distinguishable
            else ""
        )
    )

    t1_md = _df_to_markdown(table1_df)
    t2_md = _df_to_markdown(table2_df)
    eval_step = cfg.training.centralized_epochs // cfg.training.num_rounds

    doc = f"""# Secciones Actualizadas para Informe Final y Artículo

> Documento generado automáticamente desde `resultados/resumen.csv`, `resultados/tabla1_comparacion_modelos.csv`, `resultados/tabla2_efecto_epsilon.csv`, `resultados/entorno.txt` y `config.yaml`.
> Todas las comparaciones numéricas y conclusiones están calculadas directamente a partir de los resultados observados.

---

## 4. Elementos del Trabajo y Metodología

### 4.1 Lenguajes, Herramientas y Entorno Experimental
La plataforma experimental se implementó en Python con PyTorch, scikit-learn, Opacus, NumPy, Pandas, SciPy y Matplotlib, reemplazando el prototipo interactivo previo por un flujo reproducible por línea de comandos (`python -m src.run_experiments --config config.yaml && python -m src.make_report_assets`). Todas las corridas se ejecutaron en modo determinista:

```text
{env_text}
```

### 4.2 Dataset
Se utilizó el conjunto de datos público **Breast Cancer Wisconsin (Diagnostic)** (Street et al., 1993), cargado mediante `sklearn.datasets.load_breast_cancer`. Sus características principales son:

- **Tamaño y balance:** {n_total} muestras reales (212 tumores malignos, clase `0`, y 357 benignos, clase `1`), sin valores faltantes.
- **Variables predictoras:** 30 atributos numéricos continuos calculados sobre imágenes digitalizadas de biopsias por punción con aguja fina (media, error estándar y peor valor de 10 descriptores morfológicos del núcleo celular).
- **Preprocesamiento sin fuga de datos:** {split_regime_sentence} En cada repetición, `train` contiene {n_train} muestras y `test` contiene {n_test} muestras; el escalador `StandardScaler` se ajustó exclusivamente sobre el conjunto de entrenamiento correspondiente antes de transformar `test`.

### 4.3 Modelos Evaluados y Entrenamiento Centralizado
Para garantizar una comparación justa entre los esquemas centralizado y federado, se evaluaron las mismas arquitecturas con pérdida `BCEWithLogitsLoss` y optimizador `SGD` (`learning_rate = {cfg.training.learning_rate}`, `batch_size = {cfg.training.batch_size}`, `weight_decay = {cfg.training.weight_decay}`):

1. **Regresión Logística (`logreg`):** capa lineal `nn.Linear(30, 1)` (31 parámetros entrenables).
2. **Perceptrón Multicapa (`mlp`):** arquitectura `30 -> 32 -> 16 -> 1` con activaciones `ReLU` (1.537 parámetros entrenables).

La línea base **centralizada** se entrenó sobre las {n_train} muestras de entrenamiento durante `{cfg.training.centralized_epochs}` épocas totales (`{cfg.training.num_rounds}` rondas $\\times$ `{cfg.training.local_epochs}` épocas locales), evaluando el conjunto de prueba completo cada `{eval_step}` épocas.

### 4.4 Aprendizaje Federado (FedAvg) y Escenarios de Partición
El entrenamiento federado distribuyó el conjunto de entrenamiento de forma disjunta entre **$K = {cfg.federated.num_clients}$ clientes** bajo las estrategias configuradas (`{", ".join(cfg.federated.partitions)}`):

- **IID:** partición estratificada equilibrada entre los {cfg.federated.num_clients} nodos.
- **No-IID:** partición heterogénea mediante distribución de Dirichlet con $\\alpha = {cfg.federated.dirichlet_alpha:g}$ sobre las etiquetas de clase (exigiendo un mínimo de {cfg.federated.min_samples_per_client} muestras por nodo).

En cada una de las $R = {cfg.training.num_rounds}$ rondas de comunicación, cada nodo entrena localmente $E = {cfg.training.local_epochs}$ épocas y el servidor agrega los parámetros mediante **FedAvg** ponderado por tamaño de datos local ($w_{{\\text{{global}}}} = \\sum_{{k=1}}^K \\frac{{n_k}}{{N}} w_k$, McMahan et al., 2017). El modelo global se evalúa sobre las {n_test} muestras de test tras cada ronda.

### 4.5 Privacidad Diferencial (DP-SGD y Contabilidad RDP)
Se implementó **DP-SGD** (Abadi et al., 2016) por cliente mediante `GradSampleModule` y `RDPAccountant` de **Opacus** (con respaldo en `torch.func` + RDP analítico):

1. **Recorte por muestra:** para cada ejemplo del mini-lote obtenido por submuestreo de Poisson ($q_k = \\min({cfg.training.batch_size}, n_k)/n_k$), se acota la norma $L_2$ de su gradiente individual a $C = {cfg.privacy.max_grad_norm:g}$.
2. **Perturbación gaussiana:** sobre la suma de gradientes recortados se agrega ruido $\\mathcal{{N}}(0, (\\sigma_k C)^2 I)$ y se normaliza por el tamaño de lote esperado $q_k n_k$.
3. **Contabilidad exacta y calibración:** fijando $\\delta = {cfg.privacy.delta:g}$, el multiplicador $\\sigma_k$ se calibra por bisección sobre el contador **RDP** (Mironov et al., 2019) para cubrir $\\varepsilon_{{\\text{{objetivo}}}} \\in \\{{{all_eps_str}\\}}$ además del caso sin DP ($\\varepsilon = \\infty$).

**Alcance de la garantía:** provee privacidad diferencial $(\\varepsilon, \\delta)$-DP a **nivel de registro dentro de cada cliente**; dado que las particiones locales son disjuntas, por composición paralela e inmunidad al posprocesamiento el modelo global publicado preserva el presupuesto $\\varepsilon$ alcanzado ($\\max_k \\varepsilon_k \\le \\varepsilon_{{\\text{{objetivo}}}}$).

### 4.6 Ataques de Inferencia de Pertenencia (MIA)
Para auditar la fuga real de información sobre el conjunto de entrenamiento en el modelo global final de cada corrida, se ejecutaron dos evaluaciones complementarias:

1. **Ataque por umbral de pérdida (Yeom et al., 2018):** compara las pérdidas BCE por muestra del conjunto de entrenamiento (miembros) frente al conjunto de prueba no visto (no miembros), usando `-loss` como puntuación. Se reporta el **ROC-AUC**, su **intervalo de confianza al 95 % por bootstrap estratificado (`{cfg.attack.bootstrap_resamples}` remuestreos)** y la exactitud balanceada mediante validación cruzada de 5 pliegues (50/50 miembros vs. no miembros, donde azar = `0.50`).
2. **Ataque con modelos sombra (*Shadow Models*, Shokri et al., 2017):** para cada semilla y arquitectura se entrenan `{cfg.attack.shadow_models}` modelos sombra sobre mitades aleatorias estratificadas de `train` (IN vs. OUT) y se ajusta un clasificador logístico sobre `[loss, conf_true, entropy]` para medir `MIA Shadow AUC` sobre el modelo objetivo.

---

## 5. Configuración Experimental y Resultados

{split_regime_sentence} Se reporta media $\\pm$ desviación estándar muestral sobre el conjunto de prueba (`n_test = {n_test}`).

### 5.1 Comparación Global de Esquemas (Tabla 1)

**Tabla 1.** Comparación de desempeño en test entre entrenamiento centralizado, FedAvg sin privacidad y FedAvg + DP-SGD para $\\varepsilon_{{\\text{{objetivo}}}} \\in \\{{{rep_eps_str}\\}}$ (media $\\pm$ DE sobre {n_seeds} repeticiones, `n_test = {n_test}`, $\\delta = {cfg.privacy.delta:g}$).

{t1_md}

### 5.2 Efecto del Presupuesto de Privacidad $\\varepsilon$ y Auditoría MIA (Tabla 2)

**Tabla 2.** Impacto del presupuesto $\\varepsilon$ real alcanzado y del multiplicador $\\sigma$ medio sobre utilidad en test y ataques MIA (AUC por pérdida con IC 95 % bootstrap de `{cfg.attack.bootstrap_resamples}` remuestreos, columna de distinguibilidad respecto a `0.5`, AUC con `{cfg.attack.shadow_models}` *shadow models* y exactitud balanceada MIA).

{t2_md}

### 5.3 Curvas de Entrenamiento y Gráficos Cuantitativos

- **Figura 1 (IID):** `resultados/fig1_curvas_ronda.png` (`resultados/fig1_curvas_ronda.pdf`).  
  *Pie de figura:* Evolución por ronda de comunicación federada (equivalente a {eval_step} épocas centralizadas por ronda) de la pérdida BCE y exactitud en prueba bajo partición IID. Las bandas sombreadas indican $\\pm 1$ DE sobre {n_seeds} repeticiones.
- **Figura 1b (No-IID):** `resultados/fig1_curvas_ronda_non_iid.png` (`resultados/fig1_curvas_ronda_non_iid.pdf`).  
  *Pie de figura:* Evolución por ronda en prueba bajo partición No-IID (Dirichlet $\\alpha = {cfg.federated.dirichlet_alpha:g}$) frente al esquema centralizado.
- **Figura 2 (Compromiso privacidad-utilidad):** `resultados/fig2_privacidad_utilidad.png` (`resultados/fig2_privacidad_utilidad.pdf`).  
  *Pie de figura:* Exactitud y F1-score binario en test frente al $\\varepsilon$ real alcanzado (escala logarítmica, $\\delta = {cfg.privacy.delta:g}$) con barras de error $\\pm 1$ DE y líneas punteadas de referencia para FedAvg sin DP ($\\varepsilon = \\infty$).
- **Figura 3 (Efectividad del ataque MIA):** `resultados/fig3_mia_vs_epsilon.png` (`resultados/fig3_mia_vs_epsilon.pdf`).  
  *Pie de figura:* ROC-AUC y exactitud balanceada (5-fold CV) del ataque MIA por umbral de pérdida frente a $\\varepsilon$, incluyendo siempre la línea de azar aleatorio (`0.50`) y el baseline centralizado ($\\varepsilon = \\infty$).

---

## 7. Análisis Comparativo y Discusión

Las comparaciones entre configuraciones aplican el criterio estadístico de solapamiento de intervalos al 95 % ($\\text{{media}} \\pm 1.96 \\cdot \\text{{DE}} / \\sqrt{{{n_seeds}}}$) y el umbral conservador de **2 desviaciones estándar combinadas** ($|\\Delta| > 2 \\cdot \\sqrt{{\\text{{DE}}_A^2 + \\text{{DE}}_B^2}}$) antes de afirmar superioridad o mayor degradación.

1. **Verificación del Presupuesto de Privacidad:**  
   {budget_sentence}

2. **Centralizado vs. FedAvg sin Privacidad Diferencial:**  
{fed_vs_cent_block}

3. **Compromiso Privacidad-Utilidad por Arquitectura:**  
{priv_util_block}

4. **Efecto de la Heterogeneidad (IID vs. No-IID):**  
{hetero_block}

5. **Auditoría frente al Ataque de Inferencia de Pertenencia (MIA):**  
   En todas las configuraciones de `resumen.csv`, el `MIA AUC` por pérdida varió entre un mínimo de `{mia_min_row['mia_auc_mean']:.4f} ± {mia_min_row['mia_auc_std']:.4f}` (`{mia_min_row['config_id']}`) y un máximo de `{mia_max_row['mia_auc_mean']:.4f} ± {mia_max_row['mia_auc_std']:.4f}` (`{mia_max_row['config_id']}`), mientras que el `MIA Shadow AUC` se ubicó entre `{shadow_min_val:.4f}` y `{shadow_max_val:.4f}`. En `{indist_se_count}` de `{len(summary_df)}` configuraciones el AUC quedó dentro de $0.5 \\pm 2 \\cdot \\text{{EE}}$, y en `{boot_indist_count}` de `{len(summary_df)}` el IC 95 % por bootstrap incluyó `0.5`.

   {dp_mia_verdict_sentence}

   Detalle en configuraciones representativas:
{mia_detail_block}

---

## 10-11. Limitaciones y Conclusiones

### Limitaciones del Estudio
1. **Tamaño y separabilidad del dataset:** con {n_total} registros (`{n_test}` en test por repetición), pequeñas diferencias de exactitud representan pocas muestras (ver columna `n errores test (media)` en la Tabla 1) y la baja brecha de generalización limita la señal disponible para ataques MIA.
2. **Privacidad a nivel de registro vs. cliente:** DP-SGD protege registros individuales dentro de cada nodo hospitalario, no la sustitución simultánea de todos los pacientes de un nodo completo.
3. **Alcance del adversario y simulación:** la evaluación MIA contempla ataques de umbral de pérdida y `{cfg.attack.shadow_models}` *shadow models* locales, bajo simulación síncrona en CPU sin latencia de red ni abandono de nodos.

### Conclusiones
Se reemplazó el prototipo previo por un experimento reproducible sobre **Breast Cancer Wisconsin (Diagnostic)** que compara entrenamiento centralizado, **FedAvg** y **FedAvg + DP-SGD** ($\\delta = {cfg.privacy.delta:g}$). {split_regime_sentence} En los esquemas con DP-SGD, {dp_range_sentence}. {mia_summary_conclusion}

---

## 14. Referencias

- [1] M. Abadi, A. Chu, I. Goodfellow, H. B. McMahan, I. Mironov, K. Talwar, y L. Zhang. *Deep Learning with Differential Privacy*. Proceedings of ACM CCS, pp. 308–318, 2016.
- [2] H. B. McMahan, E. Moore, D. Ramage, S. Hampson, y B. A. y Arcas. *Communication-Efficient Learning of Deep Networks from Decentralized Data*. Proceedings of AISTATS, pp. 1273–1282, 2017.
- [3] I. Mironov, K. Talwar, y L. Zhang. *Rényi Differential Privacy of the Sampled Gaussian Mechanism*. arXiv:1908.10530, 2019.
- [4] B. Balle, G. Barthe, M. Gaboardi, J. Hsu, y T. Sato. *Hypothesis Testing Interpretations and Rényi Differential Privacy*. Proceedings of AISTATS, pp. 2496–2506, 2020.
- [5] S. Yeom, I. Giacomelli, M. Fredrikson, y S. Jha. *Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting*. IEEE CSF, pp. 268–282, 2018.
- [6] R. Shokri, M. Stronati, C. Song, y V. Shmatikov. *Membership Inference Attacks Against Machine Learning Models*. IEEE S&P, pp. 3–18, 2017.
- [7] W. N. Street, W. H. Wolberg, y O. L. Mangasarian. *Nuclear feature extraction for breast tumor diagnosis*. SPIE, vol. 1905, pp. 861–870, 1993.
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def generate_all_assets(
    results_dir: Path,
    docs_dir: Path = Path("docs"),
    config_path: Path = Path("config.yaml"),
) -> None:
    """Lee ``resultados_crudos.csv``, ``resumen.csv`` y ``config.yaml`` y genera activos."""
    cfg = load_config(config_path) if config_path.exists() else ProjectConfig()
    raw_path = results_dir / "resultados_crudos.csv"
    summary_path = results_dir / "resumen.csv"
    if not raw_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            f"Faltan los CSV en '{results_dir}'. Ejecute primero 'python -m src.run_experiments --config config.yaml'."
        )

    raw_df = pd.read_csv(raw_path)
    summary_df = pd.read_csv(summary_path)

    n_seeds = int(summary_df["n_seeds"].max()) if "n_seeds" in summary_df.columns else len(cfg.experiment.seeds)

    table1 = build_table1(summary_df, cfg)
    _save_table_all_formats(
        table1,
        out_dir=results_dir,
        stem="tabla1_comparacion_modelos",
        caption=f"Comparación de desempeño en test: Centralizado vs. FedAvg vs. FedAvg+DP-SGD (media ± DE sobre {n_seeds} repeticiones).",
        label="tab:comparacion_modelos",
    )

    table2 = build_table2(summary_df, cfg)
    _save_table_all_formats(
        table2,
        out_dir=results_dir,
        stem="tabla2_efecto_epsilon",
        caption="Efecto del presupuesto de privacidad ε en utilidad del modelo y ataques MIA con IC 95% bootstrap (IID vs. No-IID).",
        label="tab:efecto_epsilon",
    )

    plot_figure1_round_curves(raw_df, results_dir, cfg)
    plot_figure2_privacy_utility(summary_df, results_dir, cfg)
    plot_figure3_mia_vs_epsilon(summary_df, results_dir, cfg)
    generate_report_sections(
        results_dir=results_dir,
        docs_dir=docs_dir,
        table1_df=table1,
        table2_df=table2,
        raw_df=raw_df,
        summary_df=summary_df,
        cfg=cfg,
    )
    print(f"Tablas, figuras y secciones generadas correctamente en '{results_dir}/' y '{docs_dir}/'.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera tablas (.csv, .md, .tex), figuras (.png, .pdf) y secciones desde resultados CSV."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("resultados"),
        help="Directorio que contiene resultados_crudos.csv y resumen.csv.",
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=Path("docs"),
        help="Directorio de salida para secciones_informe.md.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Ruta al archivo YAML de configuración.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    generate_all_assets(
        args.results_dir,
        docs_dir=args.docs_dir,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
