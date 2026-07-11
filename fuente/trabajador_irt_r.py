"""Worker aislado para ajustar el modelo IRT en R.

Separar esta lógica en un proceso aparte reduce problemas de compatibilidad
entre DLL de Windows, Python y R.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fuente.entorno_ejecucion import configure_conda_r_runtime


def _to_jsonable(value: object) -> object:
    """Convierte valores de Numpy/R a tipos que se puedan guardar en JSON."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    try:
        return float(value)
    except Exception:
        return str(value)


def parse_args() -> argparse.Namespace:
    """Lee los argumentos mínimos necesarios para el worker."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    """Ajusta un modelo GRM con `mirt` y exporta parámetros y theta."""
    args = parse_args()
    configure_conda_r_runtime()

    input_csv = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_csv)

    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.conversion import localconverter

    with localconverter(ro.default_converter + pandas2ri.converter):
        r_df = ro.conversion.py2rpy(df)
    ro.globalenv["py_data"] = r_df
    ro.globalenv["theta_grid"] = ro.FloatVector(np.linspace(-3, 3, 61))
    ro.r(
        """
        suppressPackageStartupMessages(library(mirt))
        mod_grm <- mirt(py_data, 1, itemtype='graded', verbose=FALSE)
        coef_list <- coef(mod_grm, IRTpars=TRUE, simplify=TRUE)
        item_matrix <- coef_list$items
        item_names <- rownames(item_matrix)
        item_matrix_colnames <- colnames(item_matrix)
        first_item_row <- as.list(item_matrix[1, ])
        item_table <- do.call(
          rbind,
          lapply(item_names, function(nm) {
            row <- item_matrix[nm, ]
            a_name <- if ("a1" %in% names(row)) "a1" else if ("a" %in% names(row)) "a" else NA
            a <- as.numeric(ifelse(is.na(a_name), NA, row[a_name]))
            b_names <- grep("^b", names(row), value=TRUE)
            d_names <- grep("^d", names(row), value=TRUE)
            if (length(b_names) > 0) {
              bs <- as.numeric(row[b_names])
            } else {
              ds <- row[d_names]
              bs <- -as.numeric(ds) / a
            }
            item_model <- extract.item(mod_grm, match(nm, item_names))
            infos <- iteminfo(item_model, Theta=matrix(theta_grid))
            data.frame(
              item=nm,
              a=a,
              b1=as.numeric(ifelse(length(bs) >= 1, bs[1], NA)),
              b2=as.numeric(ifelse(length(bs) >= 2, bs[2], NA)),
              b3=as.numeric(ifelse(length(bs) >= 3, bs[3], NA)),
              b4=as.numeric(ifelse(length(bs) >= 4, bs[4], NA)),
              informacion_media=mean(as.numeric(infos))
            )
          })
        )
        theta_table <- data.frame(theta_full=as.numeric(fscores(mod_grm, method='EAP')[,1]))
        """
    )
    with localconverter(ro.default_converter + pandas2ri.converter):
        item_params_df = ro.conversion.rpy2py(ro.globalenv["item_table"])
        theta_df = ro.conversion.rpy2py(ro.globalenv["theta_table"])
        item_colnames = [str(value) for value in list(ro.globalenv["item_matrix_colnames"])]
        first_item_row = {
            key: _to_jsonable(value) for key, value in zip(item_colnames, list(ro.globalenv["first_item_row"]))
        }

    item_params_df.to_csv(output_dir / "parametros_irt.csv", index=False, encoding="utf-8-sig")
    theta_df.to_csv(output_dir / "estimaciones_theta.csv", index=False, encoding="utf-8-sig")
    (output_dir / "irt_worker_status.json").write_text(
        json.dumps(
            {
                "estado": "completado",
                "detalle": "Modelo graded response ajustado con mirt vía rpy2.",
                "debug_coef_columns": item_colnames,
                "debug_first_item_row": first_item_row,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()

