"""Psicometría clásica básica para la subescala de Extraversión.

El objetivo aquí es producir indicadores preliminares, no cerrar un proceso de
validación formal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fuente.catalogo_cinco_grandes import factor_label, flatten_factor_groups, resolve_factor_groups
from fuente.utilidades import save_dataframe, save_json


def cronbach_alpha(df: pd.DataFrame) -> float:
    """Calcula el alfa de Cronbach de un conjunto de ítems."""
    item_variances = df.var(axis=0, ddof=1)
    total_variance = df.sum(axis=1).var(ddof=1)
    n_items = df.shape[1]
    if total_variance == 0:
        return float("nan")
    return float((n_items / (n_items - 1)) * (1 - item_variances.sum() / total_variance))


def corrected_item_total_correlations(df: pd.DataFrame) -> dict[str, float]:
    """Calcula correlaciones ítem-total corregidas para cada ítem."""
    results: dict[str, float] = {}
    for col in df.columns:
        total_minus_item = df.drop(columns=[col]).sum(axis=1)
        results[col] = float(df[col].corr(total_minus_item))
    return results


def run_classical_psychometrics(app_config: Any, dataset_bundle: dict[str, Any]) -> dict[str, Any]:
    """Ejecuta la batería clásica mínima y exporta sus resultados."""
    root = app_config.root_dir
    df = dataset_bundle["data"].copy()
    factor_groups = resolve_factor_groups(app_config.psychometrics)
    items = flatten_factor_groups(factor_groups)
    item_df = df[items].copy()

    factor_metric_rows: list[dict[str, Any]] = []
    descriptive_rows: list[pd.DataFrame] = []
    corr_matrix_frames: list[pd.DataFrame] = []
    loading_rows: list[dict[str, Any]] = []
    warning_payload: dict[str, str] = {}
    per_factor_results: dict[str, Any] = {}

    for factor_code, factor_items in factor_groups.items():
        factor_df = df[factor_items].copy()
        alpha = cronbach_alpha(factor_df)
        item_total = corrected_item_total_correlations(factor_df)
        loadings, method, warning = _one_factor_loadings(factor_df)
        per_factor_results[factor_code] = {
            "escala": factor_label(factor_code),
            "items": factor_items,
            "alfa_cronbach": round(alpha, 4),
            "items_baja_correlacion_item_total": [item for item, value in item_total.items() if value < 0.2],
            "correlacion_item_total_corregida": {key: round(val, 4) for key, val in item_total.items()},
            "cargas_efa_un_factor": {key: round(val, 4) for key, val in loadings.items()},
            "metodo_efa": "analizador_factorial" if method == "factor_analyzer" else "pca_respaldo",
        }
        factor_metric_rows.append(
            {
                "factor": factor_code,
                "escala": factor_label(factor_code),
                "n_items": len(factor_items),
                "alfa_cronbach": round(alpha, 4),
                "metodo_efa": per_factor_results[factor_code]["metodo_efa"],
                "items_baja_correlacion_item_total": ", ".join(per_factor_results[factor_code]["items_baja_correlacion_item_total"]) or "Ninguno",
            }
        )
        descriptive_rows.append(
            factor_df.agg(["mean", "std"])
            .T.reset_index()
            .rename(columns={"index": "item", "mean": "item_mean", "std": "item_std"})
            .assign(factor=factor_code)
        )
        corr_matrix_frames.append(factor_df.corr().reset_index().rename(columns={"index": "item"}).assign(factor=factor_code))
        for item, value in loadings.items():
            loading_rows.append({"factor": factor_code, "item": item, "carga": value})
        if warning:
            warning_payload[factor_code] = warning
        _save_efa_figure(loadings, root / "salidas" / "figuras" / f"cargas_afe_{factor_code}.png", title_suffix=factor_label(factor_code))

    primary_factor = next(iter(factor_groups))
    classical_metrics = {
        "escala": app_config.project["construct"],
        "n": int(len(df)),
        "factor_metrics": per_factor_results,
        "factores_analizados": list(factor_groups.keys()),
        "advertencia_interpretacion": "Estos indicadores son evidencia preliminar, no validación completa.",
        "alfa_cronbach": per_factor_results[primary_factor]["alfa_cronbach"],
        "items_baja_correlacion_item_total": per_factor_results[primary_factor]["items_baja_correlacion_item_total"],
        "correlacion_item_total_corregida": per_factor_results[primary_factor]["correlacion_item_total_corregida"],
        "cargas_efa_un_factor": per_factor_results[primary_factor]["cargas_efa_un_factor"],
        "metodo_efa": per_factor_results[primary_factor]["metodo_efa"],
    }

    save_json(classical_metrics, root / "salidas" / "psicometria" / "metricas_clasicas.json")
    save_dataframe(pd.DataFrame(loading_rows), root / "salidas" / "psicometria" / "cargas_afe.csv")
    save_dataframe(pd.concat(descriptive_rows, ignore_index=True), root / "salidas" / "psicometria" / "descriptivos_items.csv")
    save_dataframe(pd.concat(corr_matrix_frames, ignore_index=True), root / "salidas" / "psicometria" / "matriz_correlaciones.csv")
    save_dataframe(pd.DataFrame(factor_metric_rows), root / "salidas" / "psicometria" / "metricas_factores.csv")
    _save_efa_figure(
        per_factor_results[primary_factor]["cargas_efa_un_factor"],
        root / "salidas" / "figuras" / "cargas_afe.png",
        title_suffix=factor_label(primary_factor),
    )
    if warning_payload:
        save_json({"advertencias": warning_payload}, root / "salidas" / "psicometria" / "advertencia_afe.json")
    return classical_metrics


def _one_factor_loadings(df: pd.DataFrame) -> tuple[dict[str, float], str, str | None]:
    """Intenta ajustar un factor; si falla, usa una aproximación PCA."""
    try:
        from factor_analyzer import FactorAnalyzer

        fa = FactorAnalyzer(n_factors=1, rotation=None, method="minres")
        fa.fit(df)
        loadings = fa.loadings_[:, 0]
        return dict(zip(df.columns, [float(val) for val in loadings])), "factor_analyzer", None
    except Exception as exc:
        corr = np.corrcoef(df.to_numpy().T)
        eigvals, eigvecs = np.linalg.eigh(corr)
        first = eigvecs[:, -1] * np.sqrt(max(eigvals[-1], 0))
        return dict(zip(df.columns, [float(val) for val in first])), "pca_fallback", str(exc)


def _save_efa_figure(loadings: dict[str, float], path: Path, title_suffix: str = "Extraversión") -> None:
    """Guarda un gráfico simple con las cargas del factor único."""
    items = list(loadings.keys())
    values = list(loadings.values())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(items, values, color="#2f6b7c")
    ax.axhline(0.3, color="#bc6c25", linestyle="--", linewidth=1)
    ax.set_title(f"Cargas de un factor para {title_suffix}")
    ax.set_ylabel("Carga")
    ax.set_ylim(min(-0.2, min(values) - 0.1), max(1.0, max(values) + 0.1))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)

