"""Mecanismo DP-SGD por muestra y contabilidad exacta de privacidad (RDP).

Implementa:
    1. Recorte de gradientes por muestra (``torch.func.vmap`` + ``grad``) acotado
       a ``max_grad_norm`` y perturbación gaussiana calibrada.
    2. Contabilidad de Rényi Differential Privacy (RDP) para el mecanismo gaussiano
       con submuestreo de Poisson (Mironov et al., 2019) y conversión óptima a
       ``(epsilon, delta)``-DP (Balle et al., 2020), utilizando Opacus cuando está
       disponible o cálculo analítico exacto en log-espacio con ``scipy``.
    3. Calibración automática del multiplicador de ruido ``sigma`` para alcanzar un
       ``epsilon`` objetivo dado ``delta``, tasa de muestreo y total de pasos.
"""

from __future__ import annotations

import functools
import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.special import gammaln, logsumexp
from torch import nn

try:  # pragma: no cover - opcional según compatibilidad del entorno
    from opacus.accountants import RDPAccountant as _OpacusRDPAccountant
    from opacus.accountants.analysis import rdp as _opacus_rdp
    from opacus.grad_sample import GradSampleModule as _OpacusGradSampleModule

    OPACUS_AVAILABLE = True
except Exception:  # pragma: no cover
    _OpacusRDPAccountant = None
    _opacus_rdp = None
    _OpacusGradSampleModule = None
    OPACUS_AVAILABLE = False


DEFAULT_RDP_ORDERS: tuple[int, ...] = tuple(
    list(range(2, 64)) + [64, 80, 96, 128, 192, 256, 384, 512]
)


@functools.lru_cache(maxsize=1)
def _default_opacus_alphas() -> tuple[float | int, ...]:
    if _OpacusRDPAccountant is None:
        return DEFAULT_RDP_ORDERS
    return tuple(_OpacusRDPAccountant.DEFAULT_ALPHAS) + (64, 80, 96, 128, 192, 256, 384, 512)


def compute_rdp_subsampled_gaussian(
    sample_rate: float,
    noise_multiplier: float,
    steps: int,
    orders: tuple[int, ...] | list[int] = DEFAULT_RDP_ORDERS,
) -> np.ndarray:
    """Calcula la pérdida de privacidad RDP acumulada para ``steps`` pasos de DP-SGD.

    Args:
        sample_rate: Probabilidad ``q`` de submuestreo de Poisson en ``(0, 1]``.
        noise_multiplier: Relación ``sigma = std / max_grad_norm``.
        steps: Número total de pasos acumulados.
        orders: Órdenes enteros ``alpha >= 2`` de Rényi.

    Returns:
        Arreglo con el valor ``RDP(alpha)`` acumulado para cada orden.
    """
    if steps < 0:
        raise ValueError("steps debe ser >= 0.")
    if steps == 0 or sample_rate <= 0.0:
        return np.zeros(len(orders), dtype=np.float64)
    if noise_multiplier <= 0.0:
        return np.full(len(orders), np.inf, dtype=np.float64)

    if OPACUS_AVAILABLE and _opacus_rdp is not None:
        rdp_vals = _opacus_rdp.compute_rdp(
            q=float(sample_rate),
            noise_multiplier=float(noise_multiplier),
            steps=int(steps),
            orders=list(orders),
        )
        return np.asarray(rdp_vals, dtype=np.float64)

    rdp_per_step = np.empty(len(orders), dtype=np.float64)
    q = float(sample_rate)
    sigma2 = float(noise_multiplier) ** 2

    if q >= 1.0:
        for idx, alpha in enumerate(orders):
            rdp_per_step[idx] = float(alpha) / (2.0 * sigma2)
        return rdp_per_step * steps

    log_q = math.log(q)
    log_1_minus_q = math.log1p(-q)

    for idx, alpha in enumerate(orders):
        alpha_int = int(alpha)
        if alpha_int < 2:
            raise ValueError("Los órdenes enteros de RDP deben ser >= 2.")
        ks = np.arange(0, alpha_int + 1, dtype=np.float64)
        log_binom = (
            gammaln(alpha_int + 1.0)
            - gammaln(ks + 1.0)
            - gammaln(alpha_int - ks + 1.0)
        )
        log_probs = (alpha_int - ks) * log_1_minus_q + ks * log_q
        log_gauss = ks * (ks - 1.0) / (2.0 * sigma2)
        log_a = float(logsumexp(log_binom + log_probs + log_gauss))
        rdp_per_step[idx] = log_a / (alpha_int - 1.0)

    return rdp_per_step * steps


def rdp_to_dp_epsilon(
    orders: tuple[int, ...] | list[int] | np.ndarray,
    rdp_values: np.ndarray,
    delta: float,
) -> tuple[float, float]:
    """Convierte una curva ``RDP(alpha)`` a ``(epsilon, best_alpha)`` para ``delta`` dado."""
    if not (0.0 < delta < 1.0):
        raise ValueError("delta debe estar en el intervalo abierto (0, 1).")

    if OPACUS_AVAILABLE and _opacus_rdp is not None:
        eps, best_alpha = _opacus_rdp.get_privacy_spent(
            orders=list(orders),
            rdp=list(rdp_values),
            delta=float(delta),
        )
        return float(max(eps, 0.0)), float(best_alpha)

    orders_arr = np.asarray(orders, dtype=np.float64)
    rdp_arr = np.asarray(rdp_values, dtype=np.float64)
    log_delta = math.log(delta)

    # Balle et al. (2020), Proposición 3:
    # eps(alpha) = rdp(alpha) + ln((alpha - 1) / alpha) - (ln(delta) + ln(alpha)) / (alpha - 1)
    eps_candidates = (
        rdp_arr
        + np.log((orders_arr - 1.0) / orders_arr)
        - (log_delta + np.log(orders_arr)) / (orders_arr - 1.0)
    )
    eps_candidates = np.maximum(eps_candidates, 0.0)
    best_idx = int(np.argmin(eps_candidates))
    return float(eps_candidates[best_idx]), float(orders_arr[best_idx])


@functools.lru_cache(maxsize=2048)
def _cached_rdp_per_step(
    sample_rate: float,
    noise_multiplier: float,
    use_opacus_orders: bool,
) -> np.ndarray:
    orders = _default_opacus_alphas() if use_opacus_orders else DEFAULT_RDP_ORDERS
    return compute_rdp_subsampled_gaussian(
        sample_rate=sample_rate,
        noise_multiplier=noise_multiplier,
        steps=1,
        orders=orders,
    )


@dataclass
class RDPPrivacyAccountant:
    """Contador acumulativo de privacidad RDP por cliente."""

    orders: tuple[float | int, ...] = field(default_factory=_default_opacus_alphas)
    rdp_accumulated: np.ndarray = field(init=False)
    total_steps: int = 0

    def __post_init__(self) -> None:
        self.rdp_accumulated = np.zeros(len(self.orders), dtype=np.float64)

    def step(
        self,
        noise_multiplier: float,
        sample_rate: float,
        num_steps: int = 1,
    ) -> None:
        """Registra ``num_steps`` pasos del mecanismo gaussiano submuestreado."""
        if num_steps <= 0:
            return
        self.total_steps += int(num_steps)
        use_opacus = OPACUS_AVAILABLE and _OpacusRDPAccountant is not None
        rdp_1step = _cached_rdp_per_step(
            float(sample_rate), float(noise_multiplier), use_opacus
        )
        self.rdp_accumulated += rdp_1step * int(num_steps)

    def get_epsilon(self, delta: float) -> float:
        """Devuelve el ``epsilon`` real consumido hasta el momento para ``delta``."""
        if self.total_steps == 0:
            return 0.0
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Optimal order is the largest alpha.*",
            )
            eps, _ = rdp_to_dp_epsilon(self.orders, self.rdp_accumulated, delta=delta)
        return eps


def compute_epsilon_for_schedule(
    sample_rate: float,
    noise_multiplier: float,
    steps: int,
    delta: float,
    orders: tuple[int, ...] = DEFAULT_RDP_ORDERS,
) -> float:
    """Calcula el ``epsilon`` resultante para un calendario de entrenamiento fijo."""
    use_opacus = OPACUS_AVAILABLE and _OpacusRDPAccountant is not None
    active_orders = _default_opacus_alphas() if use_opacus else orders
    rdp = _cached_rdp_per_step(
        float(sample_rate), float(noise_multiplier), use_opacus
    ) * int(steps)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Optimal order is the largest alpha.*",
        )
        eps, _ = rdp_to_dp_epsilon(active_orders, rdp, delta=delta)
    return eps


@functools.lru_cache(maxsize=1024)
def _cached_calibrate_noise_multiplier(
    sample_rate: float,
    steps: int,
    target_epsilon: float,
    delta: float,
    low: float,
    high: float,
    max_iter: int,
) -> float:
    eps_at_high = compute_epsilon_for_schedule(sample_rate, high, steps, delta)
    while eps_at_high > target_epsilon and high < 1e6:
        high *= 2.0
        eps_at_high = compute_epsilon_for_schedule(sample_rate, high, steps, delta)
    if eps_at_high > target_epsilon:
        raise RuntimeError(
            f"No fue posible alcanzar epsilon={target_epsilon} incluso con sigma={high}."
        )

    lo, hi = low, high
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        eps_mid = compute_epsilon_for_schedule(sample_rate, mid, steps, delta)
        if eps_mid <= target_epsilon:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-6 * max(1.0, hi):
            break
    return float(hi)


def calibrate_noise_multiplier(
    sample_rate: float,
    steps: int,
    target_epsilon: float,
    delta: float,
    low: float = 1e-3,
    high: float = 1000.0,
    max_iter: int = 60,
) -> float:
    """Calibra ``sigma`` por bisección para que ``epsilon_real <= target_epsilon``."""
    if target_epsilon <= 0.0:
        raise ValueError("target_epsilon debe ser > 0.")
    if steps <= 0:
        raise ValueError("steps debe ser > 0.")

    return _cached_calibrate_noise_multiplier(
        float(sample_rate),
        int(steps),
        float(target_epsilon),
        float(delta),
        float(low),
        float(high),
        int(max_iter),
    )


def compute_per_sample_gradients(
    model: nn.Module,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Calcula gradientes exactos por muestra usando ``torch.func.vmap`` y ``grad``."""
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    def single_sample_loss(
        p: dict[str, torch.Tensor],
        b: dict[str, torch.Tensor],
        x_i: torch.Tensor,
        y_i: torch.Tensor,
    ) -> torch.Tensor:
        logits = torch.func.functional_call(model, (p, b), (x_i.unsqueeze(0),))
        return nn.functional.binary_cross_entropy_with_logits(
            logits, y_i.unsqueeze(0)
        )

    per_sample_grads = torch.func.vmap(
        torch.func.grad(single_sample_loss),
        in_dims=(None, None, 0, 0),
    )(params, buffers, x_batch, y_batch)
    return per_sample_grads


def clip_per_sample_gradients(
    per_sample_grads: dict[str, torch.Tensor],
    max_grad_norm: float,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Recorta los gradientes de cada muestra para que su norma L2 no exceda ``C``.

    Returns:
        Tupla ``(gradientes_recortados, normas_post_recorte)``.
    """
    if max_grad_norm <= 0.0:
        raise ValueError("max_grad_norm debe ser estrictamente positivo.")

    first_tensor = next(iter(per_sample_grads.values()))
    batch_size = first_tensor.shape[0]
    device = first_tensor.device

    sq_norms = torch.zeros(batch_size, dtype=torch.float32, device=device)
    for grad_tensor in per_sample_grads.values():
        flat = grad_tensor.reshape(batch_size, -1)
        sq_norms += flat.pow(2).sum(dim=1)

    norms = sq_norms.sqrt()
    clip_factors = torch.clamp(max_grad_norm / (norms + 1e-12), max=1.0)

    clipped: dict[str, torch.Tensor] = {}
    for name, grad_tensor in per_sample_grads.items():
        view_shape = (batch_size,) + (1,) * (grad_tensor.ndim - 1)
        clipped[name] = grad_tensor * clip_factors.view(view_shape)

    clipped_norms = norms * clip_factors
    return clipped, clipped_norms


def wrap_dp_model(model: nn.Module) -> nn.Module:
    """Envuelve el modelo con ``GradSampleModule`` de Opacus cuando está disponible."""
    if OPACUS_AVAILABLE and _OpacusGradSampleModule is not None:
        return _OpacusGradSampleModule(model, loss_reduction="sum")
    return model


def unwrap_dp_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extrae el ``state_dict`` limpio del modelo base (sin prefijo de Opacus)."""
    if OPACUS_AVAILABLE and _OpacusGradSampleModule is not None and isinstance(
        model, _OpacusGradSampleModule
    ):
        return {k: v.detach().clone() for k, v in model._module.state_dict().items()}
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def load_dp_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Carga un ``state_dict`` limpio en un modelo estándar o envuelto con Opacus."""
    if OPACUS_AVAILABLE and _OpacusGradSampleModule is not None and isinstance(
        model, _OpacusGradSampleModule
    ):
        model._module.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)


def dp_sgd_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    max_grad_norm: float,
    noise_multiplier: float,
    expected_batch_size: float,
    generator: torch.Generator | None = None,
) -> None:
    """Ejecuta un paso de DP-SGD: recorte por muestra, suma, ruido gaussiano y actualización."""
    optimizer.zero_grad(set_to_none=True)
    noise_std = float(noise_multiplier) * float(max_grad_norm)
    scale = float(expected_batch_size)

    use_opacus_grad_sample = (
        OPACUS_AVAILABLE
        and _OpacusGradSampleModule is not None
        and isinstance(model, _OpacusGradSampleModule)
    )

    if x_batch.shape[0] > 0:
        if use_opacus_grad_sample:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Full backward hook is firing.*",
                )
                logits = model(x_batch)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, y_batch, reduction="sum"
                )
                loss.backward()
            per_sample_grads = {
                name: param.grad_sample
                for name, param in model._module.named_parameters()
                if param.requires_grad
            }
            clipped_grads, _ = clip_per_sample_gradients(
                per_sample_grads, max_grad_norm
            )
            summed_grads = {
                name: grad_tensor.sum(dim=0)
                for name, grad_tensor in clipped_grads.items()
            }
            named_params = list(model._module.named_parameters())
            for p in model._module.parameters():
                p.grad_sample = None
        else:
            per_sample_grads = compute_per_sample_gradients(model, x_batch, y_batch)
            clipped_grads, _ = clip_per_sample_gradients(
                per_sample_grads, max_grad_norm
            )
            summed_grads = {
                name: grad_tensor.sum(dim=0)
                for name, grad_tensor in clipped_grads.items()
            }
            named_params = list(model.named_parameters())
    else:
        named_params = (
            list(model._module.named_parameters())
            if use_opacus_grad_sample
            else list(model.named_parameters())
        )
        summed_grads = {
            name: torch.zeros_like(param) for name, param in named_params
        }

    for name, param in named_params:
        if not param.requires_grad:
            continue
        grad_sum = summed_grads[name]
        if noise_std > 0.0:
            gen_device = generator.device if generator is not None else grad_sum.device
            noise = torch.randn(
                grad_sum.shape,
                dtype=grad_sum.dtype,
                device=gen_device,
                generator=generator,
            ).to(device=grad_sum.device) * noise_std
            noisy_grad = (grad_sum + noise) / scale
        else:
            noisy_grad = grad_sum / scale
        param.grad = noisy_grad.detach()

    optimizer.step()


def active_dp_backend() -> str:
    """Describe el backend de contabilidad DP utilizado en el entorno actual."""
    if OPACUS_AVAILABLE:
        return "opacus (GradSampleModule + RDPAccountant)"
    return "torch.func+analytical-rdp"
