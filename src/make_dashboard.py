"""Genera un reporte HTML autocontenido (sin CDN ni servidor) a partir de los CSV de resultados."""

from __future__ import annotations

import argparse
import base64
import html
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.make_report_assets import (
    MODEL_LABELS,
    _partition_label,
    build_table1,
    build_table2,
)
from src.run_experiments import ProjectConfig, load_config


NOTICE_TEXT = "Test de 114 pacientes: diferencias menores a ~1 % equivalen a 1-2 pacientes."

SCHEME_COLORS = {
    "centralized": "#1f77b4",
    "fedavg": "#2ca02c",
    "fedavg_dp": "#d62728",
}


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _eps_sort_key(val: float) -> float:
    return 1e9 if np.isinf(val) else float(val)


def _eps_label(val: float) -> str:
    if np.isinf(val):
        return "∞ (sin DP)"
    return f"{val:g}"


def _plot_utility_vs_epsilon(
    summary_df: pd.DataFrame,
    model_key: str,
    partition_key: str,
) -> str | None:
    df = summary_df.copy()
    if model_key != "all":
        df = df[df["model"] == model_key]
    if partition_key != "all":
        df = df[df["partition"].isin([partition_key, "centralized"])]

    fed_df = df[df["scheme"].isin(["fedavg", "fedavg_dp"])].copy()
    if fed_df.empty:
        return None

    fed_df["eps_order"] = fed_df["target_epsilon"].astype(float).map(_eps_sort_key)
    fed_df = fed_df.sort_values("eps_order")

    metrics = [
        ("accuracy_mean", "accuracy_std", "Accuracy"),
        ("f1_binary_mean", "f1_binary_std", "F1 (binario)"),
        ("roc_auc_mean", "roc_auc_std", "ROC-AUC"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=False)
    groups = list(fed_df.groupby(["model", "partition"], sort=False))

    for ax, (m_col, s_col, title) in zip(axes, metrics):
        for (m, p), grp in groups:
            grp = grp.sort_values("eps_order")
            x_idx = np.arange(len(grp))
            x_labels = [_eps_label(float(e)) for e in grp["target_epsilon"]]
            y = grp[m_col].astype(float).to_numpy()
            yerr = grp[s_col].astype(float).to_numpy() if s_col in grp else np.zeros_like(y)
            label = f"{MODEL_LABELS.get(m, m)} · {p}"
            ax.errorbar(x_idx, y, yerr=yerr, marker="o", capsize=3, linewidth=1.8, label=label)
            ax.set_xticks(x_idx)
            ax.set_xticklabels(x_labels, rotation=25, ha="right", fontsize=8)

        # Referencia centralizada si aplica
        cent_df = df[df["scheme"] == "centralized"]
        for _, crow in cent_df.iterrows():
            c_val = float(crow[m_col])
            c_model = MODEL_LABELS.get(str(crow["model"]), str(crow["model"]))
            ax.axhline(c_val, linestyle="--", linewidth=1.2, alpha=0.75, label=f"Centralizado ({c_model})")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Presupuesto ε")
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        by_label = dict(zip(labels, handles))
        fig.legend(
            by_label.values(),
            by_label.keys(),
            loc="lower center",
            ncol=min(4, len(by_label)),
            fontsize=8,
            bbox_to_anchor=(0.5, -0.14),
        )
    fig.suptitle("Desempeño en Test vs. Presupuesto de Privacidad (ε)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _fig_to_base64(fig)


def _plot_mia_vs_epsilon(
    summary_df: pd.DataFrame,
    model_key: str,
    partition_key: str,
) -> str | None:
    df = summary_df[summary_df["scheme"].isin(["fedavg", "fedavg_dp"])].copy()
    if model_key != "all":
        df = df[df["model"] == model_key]
    if partition_key != "all":
        df = df[df["partition"] == partition_key]
    if df.empty or "mia_auc_mean" not in df.columns:
        return None

    df["eps_order"] = df["target_epsilon"].astype(float).map(_eps_sort_key)
    df = df.sort_values("eps_order")

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    for (m, p), grp in df.groupby(["model", "partition"], sort=False):
        grp = grp.sort_values("eps_order")
        x_idx = np.arange(len(grp))
        x_labels = [_eps_label(float(e)) for e in grp["target_epsilon"]]
        y = grp["mia_auc_mean"].astype(float).to_numpy()
        yerr = grp["mia_auc_std"].astype(float).to_numpy() if "mia_auc_std" in grp else np.zeros_like(y)
        label = f"{MODEL_LABELS.get(m, m)} · {p}"
        ax.errorbar(x_idx, y, yerr=yerr, marker="s", capsize=3, linewidth=1.8, label=label)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(x_labels, rotation=20, ha="right", fontsize=9)

    ax.axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.5, label="Azar (AUC = 0.50)")
    ax.set_ylim(0.40, 0.65)
    ax.set_title("Ataque de Inferencia de Pertenencia (MIA AUC) vs. ε", fontsize=11, fontweight="bold")
    ax.set_xlabel("Presupuesto ε")
    ax.set_ylabel("MIA ROC-AUC")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return _fig_to_base64(fig)


def _plot_round_curves(
    raw_df: pd.DataFrame | None,
    model_key: str,
    partition_key: str,
) -> str | None:
    if raw_df is None or raw_df.empty or "round" not in raw_df.columns:
        return None

    df = raw_df.copy()
    if model_key != "all":
        df = df[df["model"] == model_key]
    if partition_key != "all":
        df = df[df["partition"].isin([partition_key, "centralized"])]
    if df.empty:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    metrics = [("accuracy", "Accuracy en Test"), ("loss", "Pérdida BCE en Test")]

    grouped = df.groupby(["scheme", "target_epsilon", "round"], as_index=False).agg(
        accuracy=("accuracy", "mean"),
        loss=("loss", "mean"),
    )

    for ax, (col, title) in zip(axes, metrics):
        for (scheme, eps), grp in grouped.groupby(["scheme", "target_epsilon"], sort=False):
            grp = grp.sort_values("round")
            eps_val = float(eps)
            if scheme == "centralized":
                lbl = "Centralizado"
            elif scheme == "fedavg":
                lbl = "FedAvg (sin DP)"
            else:
                lbl = f"FedAvg+DP (ε={eps_val:g})"
            ax.plot(grp["round"], grp[col], linewidth=1.7, label=lbl)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Ronda / Época")
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[1].legend(handles, labels, fontsize=8, loc="best")
    fig.suptitle("Curvas de Aprendizaje por Ronda", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _fig_to_base64(fig)


def _df_to_filterable_html(df: pd.DataFrame, table_id: str, dirichlet_alpha: float) -> str:
    if df.empty:
        return "<p>No hay filas disponibles.</p>"

    non_iid_label = f"No-IID (Dirichlet α={dirichlet_alpha:g})"
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows_html: list[str] = []

    for _, row in df.iterrows():
        modelo_str = str(row.get("Modelo", ""))
        part_str = str(row.get("Partición", ""))

        model_key = "logreg" if "Logística" in modelo_str else ("mlp" if "MLP" in modelo_str else modelo_str)
        if part_str == "IID":
            part_key = "iid"
        elif part_str == non_iid_label or "No-IID" in part_str:
            part_key = "non_iid"
        elif part_str == "Centralizado":
            part_key = "centralized"
        else:
            part_key = part_str

        cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in row.tolist())
        rows_html.append(
            f'<tr data-model="{html.escape(model_key)}" data-partition="{html.escape(part_key)}">{cells}</tr>'
        )

    return (
        f'<div class="table-wrap"><table id="{table_id}">'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        f"</table></div>"
    )


def generate_dashboard(
    results_dir: Path = Path("resultados"),
    config_path: Path = Path("config.yaml"),
    output_path: Path | None = None,
) -> Path:
    """Genera el archivo HTML autocontenido resultados/reporte.html desde build_informe."""
    from src.explain import build_informe, read_measured_seconds_per_run, render_html

    results_dir = Path(results_dir)
    summary_path = results_dir / "resumen.csv"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"No se encontró '{summary_path}'. Ejecutá primero 'python main.py --run'."
        )

    summary_df = pd.read_csv(summary_path)
    raw_path = results_dir / "resultados_crudos.csv"
    raw_df = pd.read_csv(raw_path) if raw_path.exists() else None
    cfg: ProjectConfig = load_config(config_path)

    out_file = Path(output_path) if output_path is not None else results_dir / "reporte.html"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    measured_spr = read_measured_seconds_per_run(results_dir)
    n_seeds = int(summary_df["n_seeds"].max()) if "n_seeds" in summary_df.columns else len(cfg.experiment.seeds)
    meta = {"config_path": config_path, "config": cfg, "n_seeds": n_seeds}
    if measured_spr is not None:
        meta["elapsed"] = measured_spr * n_seeds * len(summary_df)

    informe = build_informe(
        resultados_demo={"summary_df": summary_df, "raw_df": raw_df},
        resultados_completos=summary_df,
        meta=meta,
    )
    out_file.write_text(render_html(informe), encoding="utf-8")
    return out_file


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera reporte HTML autocontenido desde resultados CSV.")
    parser.add_argument("--results-dir", type=Path, default=Path("resultados"))
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = generate_dashboard(
        results_dir=args.results_dir,
        config_path=args.config,
        output_path=args.output,
    )
    print(f"Reporte generado en: {out.resolve()}")


if __name__ == "__main__":
    main()
