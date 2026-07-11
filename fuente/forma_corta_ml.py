"""Modelado de versión corta y auditoría mínima por grupos."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fuente.catalogo_cinco_grandes import factor_label, resolve_factor_groups
from fuente.utilidades import save_dataframe, save_json


def run_ml_shortform_pipeline(app_config: Any, dataset_bundle: dict[str, Any], irt_results: dict[str, Any]) -> dict[str, Any]:
    """Entrena modelos, compara desempeño y exporta la mejor alternativa."""
    root = app_config.root_dir
    df = dataset_bundle["data"].copy()
    theta_path = root / "salidas" / "psicometria" / "estimaciones_theta.csv"
    if theta_path.exists():
        theta_df = pd.read_csv(theta_path)
        df = pd.concat([df.reset_index(drop=True), theta_df.reset_index(drop=True)], axis=1)

    factor_groups = resolve_factor_groups(app_config.psychometrics)
    multi_factor_mode = len(factor_groups) > 1 or str(app_config.ml.get("target", "")).strip().lower() == "theta_by_group"
    if multi_factor_mode:
        return _run_multi_factor_ml(app_config, df, factor_groups)
    return _run_single_factor_ml(app_config, df)


def _run_single_factor_ml(app_config: Any, df: pd.DataFrame) -> dict[str, Any]:
    """Entrena la ruta clásica de forma corta para un único factor objetivo."""
    candidate_items = list(app_config.ml["candidate_items"])
    target_name = app_config.ml.get("target", "theta_full")
    if target_name not in df.columns:
        target_name = "sum_score"

    result = _train_for_target(
        df=df,
        selected_items=_select_short_form_items(df, candidate_items, target_name, app_config.project["n_items_final"]),
        target_name=target_name,
        factor_code=str(app_config.psychometrics.get("target_factor", "E")).strip().upper() or "E",
        group_vars=app_config.ml.get("fairness_group_variables", []),
        seed=int(app_config.project["random_seed"]),
        test_size=float(app_config.ml["test_size"]),
    )

    root = app_config.root_dir
    save_dataframe(result["metrics_df"], root / "salidas" / "forma_corta_ml" / "comparacion_modelos.csv")
    save_dataframe(result["importance_df"], root / "salidas" / "forma_corta_ml" / "forma_corta_seleccionada.csv")
    save_dataframe(result["error_by_group"], root / "salidas" / "forma_corta_ml" / "error_por_grupo.csv")
    _save_predicted_vs_observed(result["predictions_df"], root / "salidas" / "figuras" / "predicho_vs_observado_ml.png")
    _save_error_by_group(result["error_by_group"], root / "salidas" / "figuras" / "error_por_grupo.png")
    save_json(result["summary"], root / "salidas" / "forma_corta_ml" / "metricas_modelo.json")
    return {
        "mode": "single_factor",
        "summary": result["summary"],
        "importance_df": result["importance_df"],
        "error_by_group": result["error_by_group"],
    }


def _run_multi_factor_ml(app_config: Any, df: pd.DataFrame, factor_groups: dict[str, list[str]]) -> dict[str, Any]:
    """Entrena y exporta una forma corta separada para cada factor configurado."""
    root = app_config.root_dir
    all_metrics: list[pd.DataFrame] = []
    all_importance: list[pd.DataFrame] = []
    all_errors: list[pd.DataFrame] = []
    factor_summaries: list[dict[str, Any]] = []

    for factor_code, candidate_items in factor_groups.items():
        target_name = f"theta_{factor_code}" if f"theta_{factor_code}" in df.columns else f"sum_score_{factor_code}"
        result = _train_for_target(
            df=df,
            selected_items=_select_short_form_items(df, candidate_items, target_name, app_config.project["n_items_final"]),
            target_name=target_name,
            factor_code=factor_code,
            group_vars=app_config.ml.get("fairness_group_variables", []),
            seed=int(app_config.project["random_seed"]),
            test_size=float(app_config.ml["test_size"]),
        )
        all_metrics.append(result["metrics_df"].assign(factor=factor_code, escala=factor_label(factor_code)))
        all_importance.append(result["importance_df"].assign(factor=factor_code, escala=factor_label(factor_code)))
        all_errors.append(result["error_by_group"].assign(factor=factor_code, escala=factor_label(factor_code)))
        factor_summaries.append(result["summary"])
        _save_predicted_vs_observed(result["predictions_df"], root / "salidas" / "figuras" / f"predicho_vs_observado_ml_{factor_code}.png")
        _save_error_by_group(result["error_by_group"], root / "salidas" / "figuras" / f"error_por_grupo_{factor_code}.png")

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    importance_df = pd.concat(all_importance, ignore_index=True)
    error_by_group = pd.concat(all_errors, ignore_index=True) if all_errors else pd.DataFrame()
    summary = {
        "modo": "multi_factor",
        "factores": factor_summaries,
        "advertencia": "Buen desempeño predictivo no equivale a validez psicométrica.",
    }
    save_dataframe(metrics_df, root / "salidas" / "forma_corta_ml" / "comparacion_modelos.csv")
    save_dataframe(importance_df, root / "salidas" / "forma_corta_ml" / "forma_corta_seleccionada.csv")
    save_dataframe(error_by_group, root / "salidas" / "forma_corta_ml" / "error_por_grupo.csv")
    save_json(summary, root / "salidas" / "forma_corta_ml" / "metricas_modelo.json")
    return {
        "mode": "multi_factor",
        "summary": summary,
        "importance_df": importance_df,
        "error_by_group": error_by_group,
    }


def _train_for_target(
    *,
    df: pd.DataFrame,
    selected_items: list[str],
    target_name: str,
    factor_code: str,
    group_vars: list[str],
    seed: int,
    test_size: float,
) -> dict[str, Any]:
    """Entrena dos modelos y conserva el mejor para un objetivo concreto."""
    X = df[selected_items]
    y = df[target_name]
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        df.index,
        test_size=test_size,
        random_state=seed,
    )

    models = {
        "ElasticNet": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", ElasticNet(alpha=0.05, l1_ratio=0.5, random_state=seed)),
            ]
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=-1,
        ),
    }

    metrics_rows: list[dict[str, Any]] = []
    best_payload: dict[str, Any] | None = None
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        payload = {
            "name": name,
            "model": model,
            "predictions": preds,
            "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "mae": float(mean_absolute_error(y_test, preds)),
            "r2": float(r2_score(y_test, preds)),
            "correlation": float(np.corrcoef(y_test, preds)[0, 1]),
        }
        metrics_rows.append(
            {
                "modelo": name,
                "rmse": round(payload["rmse"], 4),
                "mae": round(payload["mae"], 4),
                "r2": round(payload["r2"], 4),
                "correlacion": round(payload["correlation"], 4),
            }
        )
        if best_payload is None or payload["rmse"] < best_payload["rmse"]:
            best_payload = payload

    assert best_payload is not None
    importance_df = _compute_permutation_importance(best_payload["model"], X_test, y_test, selected_items)
    predictions_df = pd.DataFrame(
        {
            "index": idx_test,
            "observed": y_test.to_numpy(),
            "predicted": best_payload["predictions"],
        }
    )
    predictions_df = predictions_df.merge(df.reset_index().rename(columns={"index": "index"}), on="index", how="left")
    error_by_group = _compute_error_by_group(predictions_df, group_vars)

    summary = {
        "factor": factor_code,
        "escala": factor_label(factor_code),
        "mejor_modelo": best_payload["name"],
        "items_seleccionados": selected_items,
        "rmse": round(best_payload["rmse"], 4),
        "mae": round(best_payload["mae"], 4),
        "r2": round(best_payload["r2"], 4),
        "correlacion": round(best_payload["correlation"], 4),
        "objetivo_usado": target_name,
    }
    return {
        "summary": summary,
        "metrics_df": pd.DataFrame(metrics_rows),
        "importance_df": importance_df,
        "error_by_group": error_by_group,
        "predictions_df": predictions_df,
    }


def _select_short_form_items(df: pd.DataFrame, items: list[str], target_name: str, n_items_final: int) -> list[str]:
    """Selecciona un subconjunto inicial de ítems por correlación con el objetivo."""
    k = min(len(items), max(5, int(n_items_final) // 2))
    corrs = {item: abs(float(df[item].corr(df[target_name]))) for item in items}
    return [item for item, _ in sorted(corrs.items(), key=lambda kv: kv[1], reverse=True)[:k]]


def _compute_permutation_importance(model: Any, X_test: pd.DataFrame, y_test: pd.Series, selected_items: list[str]) -> pd.DataFrame:
    """Calcula importancia por permutación para interpretar mejor el modelo."""
    result = permutation_importance(model, X_test, y_test, n_repeats=20, random_state=123, n_jobs=-1)
    return pd.DataFrame(
        {
            "item": selected_items,
            "importancia_permutacion_media": result.importances_mean,
            "importancia_permutacion_desviacion": result.importances_std,
        }
    ).sort_values("importancia_permutacion_media", ascending=False)


def _compute_error_by_group(predictions_df: pd.DataFrame, group_vars: list[str]) -> pd.DataFrame:
    """Resume el error predictivo por grupo para una auditoría pedagógica mínima."""
    rows: list[dict[str, Any]] = []
    global_mae = mean_absolute_error(predictions_df["observed"], predictions_df["predicted"])
    for group_var in group_vars:
        if group_var not in predictions_df.columns:
            continue
        for group, subset in predictions_df.groupby(group_var, dropna=False):
            n = len(subset)
            mae = mean_absolute_error(subset["observed"], subset["predicted"])
            rmse = np.sqrt(mean_squared_error(subset["observed"], subset["predicted"]))
            rows.append(
                {
                    "variable_grupo": _translate_group_variable(group_var),
                    "grupo": str(group),
                    "n": int(n),
                    "mae": round(float(mae), 4),
                    "rmse": round(float(rmse), 4),
                    "brecha_error_vs_global": round(float(mae - global_mae), 4),
                    "bandera_interpretacion": "no_interpretar" if n < 100 else "",
                }
            )
    if not rows:
        return pd.DataFrame(columns=["variable_grupo", "grupo", "n", "mae", "rmse", "brecha_error_vs_global", "bandera_interpretacion"])
    return pd.DataFrame(rows)


def _save_predicted_vs_observed(df: pd.DataFrame, path: Path) -> None:
    """Guarda una dispersión simple para inspección rápida del ajuste predictivo."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(df["observed"], df["predicted"], alpha=0.5, color="#386641")
    min_val = min(df["observed"].min(), df["predicted"].min())
    max_val = max(df["observed"].max(), df["predicted"].max())
    ax.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="#bc6c25")
    ax.set_xlabel("Observado")
    ax.set_ylabel("Predicho")
    ax.set_title("Predicción de versión corta")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_error_by_group(df: pd.DataFrame, path: Path) -> None:
    """Guarda la visualización del error absoluto medio por grupo."""
    fig, ax = plt.subplots(figsize=(8, 5))
    if df.empty:
        ax.text(0.5, 0.5, "Sin grupos disponibles", ha="center", va="center")
        ax.axis("off")
    else:
        labels = [f"{row.variable_grupo}:{row.grupo}" for row in df.itertuples()]
        ax.bar(labels, df["mae"], color="#6a994e")
        ax.set_ylabel("MAE")
        ax.set_title("Error absoluto medio por grupo")
        ax.tick_params(axis="x", rotation=75)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _translate_group_variable(value: str) -> str:
    """Traduce nombres de columnas frecuentes a etiquetas más legibles."""
    mapping = {
        "gender": "genero",
        "age_group": "grupo_edad",
        "country": "pais",
    }
    return mapping.get(value, value)

