"""Ejecutor reproducible de experimentos: Centralizado vs. FedAvg vs. FedAvg+DP."""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.metadata
import multiprocessing
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class DatasetConfig:
    name: str = "breast_cancer"
    test_size: float = 0.2


@dataclass(frozen=True)
class TrainingConfig:
    num_rounds: int = 30
    local_epochs: int = 2
    centralized_epochs: int = 60
    batch_size: int = 16
    learning_rate: float = 0.05
    momentum: float = 0.0
    weight_decay: float = 0.0


@dataclass(frozen=True)
class FederatedConfig:
    num_clients: int = 5
    partitions: tuple[str, ...] = ("iid", "non_iid")
    dirichlet_alpha: float = 0.5
    min_samples_per_client: int = 20


@dataclass(frozen=True)
class PrivacyConfig:
    max_grad_norm: float = 1.0
    delta: float = 1e-5
    target_epsilons: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
    backend: str = "auto"


@dataclass(frozen=True)
class AttackConfig:
    bootstrap_resamples: int = 1000
    shadow_models: int = 5


@dataclass(frozen=True)
class ExperimentControlConfig:
    seeds: tuple[int, ...] = (42, 123, 456, 789, 1024, 2024, 3141, 4242, 5555, 7777)
    deterministic: bool = True
    device: str = "cpu"
    seconds_per_run: float = 1.3


@dataclass(frozen=True)
class PathsConfig:
    output_dir: str = "resultados"
    docs_dir: str = "docs"


@dataclass(frozen=True)
class ProjectConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    models: tuple[str, ...] = ("logreg", "mlp")
    training: TrainingConfig = field(default_factory=TrainingConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    experiment: ExperimentControlConfig = field(default_factory=ExperimentControlConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


def validate_config(cfg: ProjectConfig) -> None:
    """Valida invariantes críticos de configuración antes de iniciar el experimento."""
    if cfg.training.num_rounds <= 0:
        raise ValueError("training.num_rounds debe ser > 0.")
    if cfg.training.local_epochs <= 0:
        raise ValueError("training.local_epochs debe ser > 0.")
    if cfg.training.centralized_epochs <= 0:
        raise ValueError("training.centralized_epochs debe ser > 0.")
    if cfg.training.centralized_epochs % cfg.training.num_rounds != 0:
        raise ValueError(
            f"training.centralized_epochs ({cfg.training.centralized_epochs}) debe ser "
            f"múltiplo exacto de training.num_rounds ({cfg.training.num_rounds})."
        )
    if not cfg.experiment.seeds:
        raise ValueError("experiment.seeds no puede estar vacío.")
    if not cfg.privacy.target_epsilons:
        raise ValueError("privacy.target_epsilons no puede estar vacío.")


def load_config(config_path: Path) -> ProjectConfig:
    """Carga ``config.yaml`` en dataclasses tipadas y valida su consistencia."""
    with config_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    attack_raw = raw.get("attack", {})
    cfg = ProjectConfig(
        dataset=DatasetConfig(
            name=str(raw["dataset"]["name"]),
            test_size=float(raw["dataset"]["test_size"]),
        ),
        models=tuple(raw["models"]),
        training=TrainingConfig(**raw["training"]),
        federated=FederatedConfig(
            num_clients=int(raw["federated"]["num_clients"]),
            partitions=tuple(raw["federated"]["partitions"]),
            dirichlet_alpha=float(raw["federated"]["dirichlet_alpha"]),
            min_samples_per_client=int(raw["federated"]["min_samples_per_client"]),
        ),
        privacy=PrivacyConfig(
            max_grad_norm=float(raw["privacy"]["max_grad_norm"]),
            delta=float(raw["privacy"]["delta"]),
            target_epsilons=tuple(float(e) for e in raw["privacy"]["target_epsilons"]),
            backend=str(raw["privacy"].get("backend", "auto")),
        ),
        attack=AttackConfig(
            bootstrap_resamples=int(attack_raw.get("bootstrap_resamples", 1000)),
            shadow_models=int(attack_raw.get("shadow_models", 5)),
        ),
        experiment=ExperimentControlConfig(
            seeds=tuple(int(s) for s in raw["experiment"]["seeds"]),
            deterministic=bool(raw["experiment"]["deterministic"]),
            device=str(raw["experiment"]["device"]),
            seconds_per_run=float(raw["experiment"].get("seconds_per_run", 1.3)),
        ),
        paths=PathsConfig(**raw["paths"]),
    )
    validate_config(cfg)
    return cfg


def _package_version(pkg_name: str) -> str:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "no instalado"


def write_environment_report(
    output_dir: Path,
    cfg: ProjectConfig,
    elapsed_seconds: float | None = None,
) -> Path:
    """Registra versiones de librerías y hardware (sin rutas absolutas ni datos personales)."""
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    from src.privacy import active_dp_backend

    env_path = output_dir / "entorno.txt"
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "N/A"

    lines = [
        "=== Entorno de Ejecución Reproducible ===",
        f"Python: {sys.version.split()[0]}",
        f"Sistema operativo: {platform.system()} {platform.release()} ({platform.machine()})",
        f"Procesador: {platform.processor() or 'N/A'}",
        f"Dispositivo configurado: {cfg.experiment.device}",
        f"CUDA disponible: {cuda_available} (GPU: {gpu_name})",
        f"Modo determinista PyTorch: {cfg.experiment.deterministic}",
        f"Backend DP activo: {active_dp_backend()}",
        f"Semillas (split + entrenamiento): {list(cfg.experiment.seeds)}",
        "",
        "=== Versiones de Librerías ===",
    ]
    for pkg in [
        "torch",
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "scipy",
        "PyYAML",
        "pytest",
        "opacus",
    ]:
        lines.append(f"{pkg}: {_package_version(pkg)}")

    if elapsed_seconds is not None:
        n_specs = len(_build_experiment_specs(cfg))
        total_runs = max(1, len(cfg.experiment.seeds) * n_specs)
        lines.extend(
            [
                "",
                f"Tiempo total de ejecución (s): {elapsed_seconds:.2f}",
                f"Segundos por corrida: {elapsed_seconds / total_runs:.2f}",
            ]
        )

    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return env_path


def _build_experiment_specs(cfg: ProjectConfig) -> list[dict[str, Any]]:
    """Construye la lista ordenada de configuraciones experimentales a ejecutar."""
    specs: list[dict[str, Any]] = []
    for model_name in cfg.models:
        specs.append(
            {
                "config_id": f"{model_name}__centralized",
                "model": model_name,
                "scheme": "centralized",
                "partition": "centralized",
                "dp_enabled": False,
                "target_epsilon": float("inf"),
            }
        )
        for partition in cfg.federated.partitions:
            specs.append(
                {
                    "config_id": f"{model_name}__fedavg__{partition}",
                    "model": model_name,
                    "scheme": "fedavg",
                    "partition": partition,
                    "dp_enabled": False,
                    "target_epsilon": float("inf"),
                }
            )
            for eps in sorted(cfg.privacy.target_epsilons):
                eps_label = f"{eps:g}"
                specs.append(
                    {
                        "config_id": f"{model_name}__fedavg_dp__{partition}__eps_{eps_label}",
                        "model": model_name,
                        "scheme": "fedavg_dp",
                        "partition": partition,
                        "dp_enabled": True,
                        "target_epsilon": float(eps),
                    }
                )
    return specs


def _run_single_seed(
    seed: int,
    cfg: ProjectConfig,
    on_run_complete: Any = None,
    seed_index: int = 1,
    total_seeds: int = 1,
) -> list[dict[str, Any]]:
    """Ejecuta todas las configuraciones para una semilla dada (split propio)."""
    import torch

    from src.attacks import evaluate_membership_inference_attack, fit_shadow_attack_model
    from src.data import load_and_split_breast_cancer
    from src.federated import train_centralized, train_federated

    if cfg.experiment.device == "cpu":
        torch.set_num_threads(1)

    split = load_and_split_breast_cancer(
        test_size=cfg.dataset.test_size,
        split_seed=seed,
    )
    specs = _build_experiment_specs(cfg)
    centralized_eval_step = cfg.training.centralized_epochs // cfg.training.num_rounds

    shadow_attackers: dict[str, Any] = {}
    if cfg.attack.shadow_models > 0:
        for model_name in cfg.models:
            shadow_attackers[model_name] = fit_shadow_attack_model(
                X_train=split.X_train,
                y_train=split.y_train,
                model_name=model_name,
                n_shadows=cfg.attack.shadow_models,
                epochs=cfg.training.centralized_epochs,
                batch_size=cfg.training.batch_size,
                learning_rate=cfg.training.learning_rate,
                momentum=cfg.training.momentum,
                weight_decay=cfg.training.weight_decay,
                seed=seed,
                device=cfg.experiment.device,
            )

    seed_rows: list[dict[str, Any]] = []
    for spec in specs:
        if spec["scheme"] == "centralized":
            model, history = train_centralized(
                split=split,
                model_name=spec["model"],
                num_rounds=cfg.training.num_rounds,
                local_epochs=centralized_eval_step,
                batch_size=cfg.training.batch_size,
                learning_rate=cfg.training.learning_rate,
                momentum=cfg.training.momentum,
                weight_decay=cfg.training.weight_decay,
                seed=seed,
                deterministic=cfg.experiment.deterministic,
                device=cfg.experiment.device,
            )
        else:
            target_eps = spec["target_epsilon"] if spec["dp_enabled"] else None
            model, history = train_federated(
                split=split,
                model_name=spec["model"],
                partition_strategy=spec["partition"],
                num_clients=cfg.federated.num_clients,
                num_rounds=cfg.training.num_rounds,
                local_epochs=cfg.training.local_epochs,
                batch_size=cfg.training.batch_size,
                learning_rate=cfg.training.learning_rate,
                momentum=cfg.training.momentum,
                weight_decay=cfg.training.weight_decay,
                dirichlet_alpha=cfg.federated.dirichlet_alpha,
                min_samples_per_client=cfg.federated.min_samples_per_client,
                target_epsilon=target_eps,
                delta=cfg.privacy.delta,
                max_grad_norm=cfg.privacy.max_grad_norm,
                seed=seed,
                deterministic=cfg.experiment.deterministic,
                device=cfg.experiment.device,
            )

        mia_metrics = evaluate_membership_inference_attack(
            model=model,
            X_train=split.X_train,
            y_train=split.y_train,
            X_test=split.X_test,
            y_test=split.y_test,
            seed=seed,
            bootstrap_resamples=cfg.attack.bootstrap_resamples,
            shadow_attack_model=shadow_attackers.get(spec["model"]),
            device=cfg.experiment.device,
        )

        for item in history:
            is_final = int(item["round"]) == cfg.training.num_rounds
            seed_rows.append(
                {
                    "config_id": spec["config_id"],
                    "model": spec["model"],
                    "scheme": spec["scheme"],
                    "partition": spec["partition"],
                    "dp_enabled": spec["dp_enabled"],
                    "target_epsilon": spec["target_epsilon"],
                    "delta": cfg.privacy.delta if spec["dp_enabled"] else np.nan,
                    "seed": seed,
                    "split_seed": split.split_seed,
                    "n_train": split.n_train,
                    "n_test": split.n_test,
                    "round": int(item["round"]),
                    "is_final_round": is_final,
                    "epsilon_achieved": float(item["epsilon_achieved"]),
                    "noise_multiplier": float(item["noise_multiplier"]),
                    "loss": float(item["loss"]),
                    "accuracy": float(item["accuracy"]),
                    "f1_binary": float(item["f1_binary"]),
                    "f1_macro": float(item["f1_macro"]),
                    "precision": float(item["precision"]),
                    "recall": float(item["recall"]),
                    "roc_auc": float(item["roc_auc"]),
                    "mia_auc": mia_metrics["mia_auc"] if is_final else np.nan,
                    "mia_auc_ci_low": (
                        mia_metrics["mia_auc_ci_low"] if is_final else np.nan
                    ),
                    "mia_auc_ci_high": (
                        mia_metrics["mia_auc_ci_high"] if is_final else np.nan
                    ),
                    "mia_accuracy": mia_metrics["mia_accuracy"] if is_final else np.nan,
                    "mia_shadow_auc": (
                        mia_metrics["mia_shadow_auc"] if is_final else np.nan
                    ),
                    "mean_train_loss": (
                        mia_metrics["mean_train_loss"] if is_final else np.nan
                    ),
                    "mean_test_loss": (
                        mia_metrics["mean_test_loss"] if is_final else np.nan
                    ),
                }
            )

        if on_run_complete is not None:
            final_acc = float(history[-1]["accuracy"]) if history else 0.0
            on_run_complete(
                spec=spec,
                seed_index=seed_index,
                total_seeds=total_seeds,
                accuracy=final_acc,
            )
    return seed_rows


def build_summary_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa las rondas finales por configuración y calcula media y desviación estándar."""
    final_df = raw_df[raw_df["is_final_round"]].copy()
    group_cols = [
        "config_id",
        "model",
        "scheme",
        "partition",
        "dp_enabled",
        "target_epsilon",
    ]
    metric_cols = [
        "epsilon_achieved",
        "noise_multiplier",
        "accuracy",
        "f1_binary",
        "f1_macro",
        "roc_auc",
        "loss",
        "precision",
        "recall",
        "mia_auc",
        "mia_auc_ci_low",
        "mia_auc_ci_high",
        "mia_accuracy",
        "mia_shadow_auc",
        "mean_train_loss",
        "mean_test_loss",
    ]

    rows: list[dict[str, Any]] = []
    for keys, group in final_df.groupby(group_cols, sort=False):
        row: dict[str, Any] = dict(zip(group_cols, keys))
        row["n_seeds"] = int(len(group))
        row["n_distinct_splits"] = int(group["split_seed"].nunique())
        row["n_train"] = int(group["n_train"].iloc[0])
        row["n_test"] = int(group["n_test"].iloc[0])
        for col in metric_cols:
            vals = group[col].to_numpy(dtype=np.float64)
            if np.all(np.isinf(vals)):
                row[f"{col}_mean"] = float("inf")
                row[f"{col}_std"] = 0.0
            elif np.all(np.isnan(vals)):
                row[f"{col}_mean"] = float("nan")
                row[f"{col}_std"] = float("nan")
            else:
                row[f"{col}_mean"] = float(np.nanmean(vals))
                row[f"{col}_std"] = float(
                    np.nanstd(vals, ddof=1) if len(vals) > 1 else 0.0
                )
        rows.append(row)

    return pd.DataFrame(rows)


def run_all_experiments(
    cfg: ProjectConfig,
    workers: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ejecuta todo el diseño experimental con split distinto por semilla."""
    validate_config(cfg)
    t_start = time.perf_counter()

    specs = _build_experiment_specs(cfg)
    spec_order = {spec["config_id"]: idx for idx, spec in enumerate(specs)}
    n_seeds = len(cfg.experiment.seeds)

    if workers is None:
        max_cpu = os.cpu_count() or 1
        effective_workers = min(4, n_seeds, max_cpu) if cfg.experiment.device == "cpu" else 1
    else:
        effective_workers = max(1, min(workers, n_seeds))

    raw_rows: list[dict[str, Any]] = []
    if effective_workers > 1:
        print(
            f"Ejecutando {n_seeds} semillas en paralelo ({effective_workers} procesos, "
            f"1 hilo PyTorch/proceso)...",
            flush=True,
        )
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=effective_workers, mp_context=ctx
        ) as executor:
            futures = {
                executor.submit(_run_single_seed, seed, cfg): seed
                for seed in cfg.experiment.seeds
            }
            for done_count, fut in enumerate(
                concurrent.futures.as_completed(futures), start=1
            ):
                seed_done = futures[fut]
                raw_rows.extend(fut.result())
                print(
                    f"[Completada semilla {done_count}/{n_seeds}: seed={seed_done}]",
                    flush=True,
                )
    else:
        for seed_idx, seed in enumerate(cfg.experiment.seeds, start=1):
            print(
                f"[Semilla {seed_idx}/{n_seeds}: seed={seed}] "
                f"Split estratificado 80/20 (split_seed={seed})...",
                flush=True,
            )
            raw_rows.extend(_run_single_seed(seed, cfg))

    raw_df = pd.DataFrame(raw_rows)
    raw_df["_order"] = raw_df["config_id"].map(spec_order)
    raw_df = (
        raw_df.sort_values(by=["_order", "seed", "round"])
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    summary_df = build_summary_table(raw_df)

    output_dir = Path(cfg.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(output_dir / "resultados_crudos.csv", index=False)
    summary_df.to_csv(output_dir / "resumen.csv", index=False)

    elapsed = time.perf_counter() - t_start
    write_environment_report(output_dir, cfg, elapsed_seconds=elapsed)
    print(
        f"Experimentos completados ({len(specs)} configuraciones x {n_seeds} semillas) "
        f"en {elapsed:.1f}s. Resultados guardados en '{cfg.paths.output_dir}/'."
    )
    return raw_df, summary_df


def run_demo_experiments(
    n_seeds: int,
    cfg: ProjectConfig,
    output_dir: Path = Path("resultados_demo"),
    on_run_complete: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Ejecuta desde cero con N semillas y guarda en output_dir (nunca en resultados/)."""
    from dataclasses import replace

    seeds = _select_n_seeds(cfg.experiment.seeds, n_seeds)
    demo_cfg = replace(
        cfg,
        experiment=replace(cfg.experiment, seeds=seeds),
        paths=replace(cfg.paths, output_dir=str(output_dir)),
    )
    validate_config(demo_cfg)
    t_start = time.perf_counter()

    specs = _build_experiment_specs(demo_cfg)
    spec_order = {spec["config_id"]: idx for idx, spec in enumerate(specs)}

    raw_rows: list[dict[str, Any]] = []
    for seed_idx, seed in enumerate(demo_cfg.experiment.seeds, start=1):
        raw_rows.extend(
            _run_single_seed(
                seed,
                demo_cfg,
                on_run_complete=on_run_complete,
                seed_index=seed_idx,
                total_seeds=len(seeds),
            )
        )

    raw_df = pd.DataFrame(raw_rows)
    raw_df["_order"] = raw_df["config_id"].map(spec_order)
    raw_df = (
        raw_df.sort_values(by=["_order", "seed", "round"])
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    summary_df = build_summary_table(raw_df)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_path / "resultados_crudos.csv", index=False)
    summary_df.to_csv(out_path / "resumen.csv", index=False)
    elapsed = time.perf_counter() - t_start
    write_environment_report(out_path, demo_cfg, elapsed_seconds=elapsed)
    return raw_df, summary_df, elapsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta experimentos reproducibles de Aprendizaje Federado con DP-SGD."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Ruta al archivo YAML de configuración.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Número de procesos paralelos por semilla (por defecto: hasta 4 en CPU).",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=None,
        help="Cantidad N de semillas a ejecutar (recorta o extiende la lista de config.yaml).",
    )
    return parser.parse_args(argv)


def _select_n_seeds(base_seeds: tuple[int, ...], n: int) -> tuple[int, ...]:
    if n <= len(base_seeds):
        return base_seeds[:n]
    extra = tuple(base_seeds[-1] + 1000 * i for i in range(1, n - len(base_seeds) + 1))
    return base_seeds + extra


def main(argv: list[str] | None = None) -> None:
    from dataclasses import replace

    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.num_seeds is not None and args.num_seeds > 0:
        cfg = replace(
            cfg,
            experiment=replace(
                cfg.experiment,
                seeds=_select_n_seeds(cfg.experiment.seeds, args.num_seeds),
            ),
        )
    run_all_experiments(cfg, workers=args.workers)


if __name__ == "__main__":
    main()
