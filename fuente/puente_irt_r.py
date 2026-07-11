"""Puente entre Python y R para IRT."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

import pandas as pd

from fuente.catalogo_cinco_grandes import factor_label, resolve_factor_groups
from fuente.entorno_ejecucion import configure_conda_r_runtime
from fuente.utilidades import save_dataframe, save_json


def run_optional_irt(app_config: Any, dataset_bundle: dict[str, Any]) -> dict[str, Any]:
    """Ejecuta IRT con `mirt` por factor; si falla, deja una traza clara."""
    root = app_config.root_dir
    factor_groups = resolve_factor_groups(app_config.psychometrics)
    df = dataset_bundle["data"].copy()
    theta_df = _default_theta_frame(df, factor_groups)
    configure_conda_r_runtime()
    diagnostics = {
        "R_HOME": os.environ.get("R_HOME"),
        "rscript_on_path": False,
        "rpy2_importable": False,
        "rpy2_error": None,
    }

    try:
        probe = subprocess.run(
            ["where.exe", "Rscript"],
            capture_output=True,
            text=True,
            check=False,
        )
        diagnostics["rscript_on_path"] = probe.returncode == 0
        diagnostics["rscript_path"] = probe.stdout.strip()
    except Exception as exc:
        diagnostics["rscript_probe_error"] = str(exc)

    item_param_frames: list[pd.DataFrame] = []
    try:
        diagnostics["rpy2_importable"] = True
        factor_runs: dict[str, Any] = {}
        for factor_code, factor_items in factor_groups.items():
            worker_input = root / "datos" / "intermedios" / f"entrada_irt_{factor_code}.csv"
            worker_output_dir = root / "datos" / "intermedios" / f"trabajador_irt_{factor_code}"
            df[factor_items].to_csv(worker_input, index=False, encoding="utf-8-sig")
            worker_cmd = [
                sys.executable,
                "-m",
                "fuente.trabajador_irt_r",
                "--input-csv",
                str(worker_input),
                "--output-dir",
                str(worker_output_dir),
            ]
            worker_run = subprocess.run(
                worker_cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            factor_runs[factor_code] = {
                "worker_returncode": worker_run.returncode,
                "worker_stdout": worker_run.stdout[-1000:] if worker_run.stdout else "",
                "worker_stderr": worker_run.stderr[-1000:] if worker_run.stderr else "",
            }
            if worker_run.returncode != 0:
                raise RuntimeError(f"Worker IRT {factor_code} terminó con error: {worker_run.stderr or worker_run.stdout}")

            factor_params = pd.read_csv(worker_output_dir / "parametros_irt.csv")
            factor_params["factor"] = factor_code
            item_param_frames.append(factor_params)

            factor_theta = pd.read_csv(worker_output_dir / "estimaciones_theta.csv").rename(
                columns={"theta_full": f"theta_{factor_code}"}
            )
            theta_df[f"theta_{factor_code}"] = factor_theta[f"theta_{factor_code}"]

        diagnostics["worker_factors"] = factor_runs
        status = "completado"
        reason = "Modelo graded response ajustado con mirt vía rpy2 por factor."
    except Exception as exc:
        status = "omitido"
        reason = f"IRT omitido porque R/rpy2 no está disponible: {exc}"
        diagnostics["rpy2_error"] = str(exc)

    item_params_df = (
        pd.concat(item_param_frames, ignore_index=True)
        if item_param_frames
        else pd.DataFrame(columns=["factor", "item", "a", "b1", "b2", "b3", "b4", "informacion_media"])
    )
    if len(factor_groups) == 1:
        only_factor = next(iter(factor_groups))
        theta_df = theta_df.rename(columns={f"theta_{only_factor}": "theta_full"})

    save_dataframe(theta_df, root / "salidas" / "psicometria" / "estimaciones_theta.csv")
    save_dataframe(item_params_df, root / "salidas" / "psicometria" / "parametros_irt.csv")
    result = {
        "estado": status,
        "detalle": reason,
        "columnas_theta": list(theta_df.columns),
        "factores_analizados": [
            {"factor": factor_code, "escala": factor_label(factor_code), "n_items": len(factor_items)}
            for factor_code, factor_items in factor_groups.items()
        ],
        "diagnosticos": diagnostics,
    }
    save_json(result, root / "salidas" / "psicometria" / "estado_irt.json")
    return result


def _default_theta_frame(df: pd.DataFrame, factor_groups: dict[str, list[str]]) -> pd.DataFrame:
    """Construye thetas estandarizados por suma como respaldo."""
    payload: dict[str, Any] = {}
    for factor_code, factor_items in factor_groups.items():
        total = df[factor_items].sum(axis=1)
        payload[f"theta_{factor_code}"] = (total - total.mean()) / total.std(ddof=0)
    return pd.DataFrame(payload)

