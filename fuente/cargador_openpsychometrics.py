"""Carga y preparación de la base abierta BIG5 de Open Psychometrics.

Este módulo intenta descargar, extraer y limpiar la base. Si algo falla, crea
una muestra sintética para que el laboratorio siga siendo reproducible.
"""

from __future__ import annotations

from pathlib import Path
import zipfile
from typing import Any

import numpy as np
import pandas as pd
import requests

from fuente.catalogo_cinco_grandes import flatten_factor_groups, resolve_factor_groups, resolve_reverse_items
from fuente.utilidades import save_dataframe, save_json


def download_big5(url: str, zip_path: Path) -> dict[str, Any]:
    """Descarga el archivo ZIP con los datos abiertos."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        zip_path.write_bytes(response.content)
        return {"estado": "descargado", "ruta": str(zip_path)}
    except Exception as exc:
        return {"estado": "fallo", "ruta": str(zip_path), "error": str(exc)}


def extract_big5_zip(zip_path: Path, external_dir: Path) -> dict[str, Any]:
    """Extrae el CSV y el codebook desde el ZIP descargado."""
    external_dir.mkdir(parents=True, exist_ok=True)
    csv_path = external_dir / "BIG5.csv"
    txt_path = external_dir / "BIG5_codebook.txt"
    if not zip_path.exists():
        return {"estado": "zip_no_encontrado"}

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        csv_member = next((name for name in names if name.lower().endswith(".csv")), None)
        txt_member = next((name for name in names if name.lower().endswith(".txt")), None)
        if csv_member:
            csv_path.write_bytes(zf.read(csv_member))
        if txt_member:
            txt_path.write_bytes(zf.read(txt_member))
    return {
        "estado": "extraido",
        "ruta_csv": str(csv_path),
        "ruta_codebook": str(txt_path),
    }


def load_big5(csv_path: Path) -> pd.DataFrame:
    """Lee el archivo de datos probando varios separadores posibles."""
    for kwargs in ({"sep": "\t"}, {"sep": ","}, {"sep": None, "engine": "python"}):
        try:
            df = pd.read_csv(csv_path, **kwargs)
            if {"E1", "E2", "E3"}.issubset(df.columns):
                return df
        except Exception:
            continue
    raise ValueError(f"No se pudo leer {csv_path} con un separador compatible.")


def clean_likert_items(df: pd.DataFrame, items: list[str]) -> pd.DataFrame:
    """Limpia respuestas Likert y elimina filas inválidas o incompletas."""
    cleaned = df.copy()
    for item in items:
        cleaned[item] = pd.to_numeric(cleaned[item], errors="coerce")
    cleaned = cleaned.dropna(subset=items)
    cleaned = cleaned[(cleaned[items] >= 1).all(axis=1) & (cleaned[items] <= 5).all(axis=1)]
    return cleaned


def reverse_score_items(df: pd.DataFrame, reverse_items: list[str], scale_min: int = 1, scale_max: int = 5) -> pd.DataFrame:
    """Invierte la puntuación de los ítems redactados en sentido contrario."""
    reversed_df = df.copy()
    for item in reverse_items:
        reversed_df[item] = (scale_max + scale_min) - reversed_df[item]
    return reversed_df


def sample_adults(df: pd.DataFrame, min_age: int, sample_size: int, seed: int) -> pd.DataFrame:
    """Filtra adultos y toma una muestra reproducible del tamaño pedido."""
    sampled = df.copy()
    age_col = next((col for col in df.columns if col.lower() in {"age", "engnat", "age_group"}), None)
    if age_col and age_col.lower() == "age":
        sampled[age_col] = pd.to_numeric(sampled[age_col], errors="coerce")
        sampled = sampled[sampled[age_col] >= min_age]
    if len(sampled) > sample_size:
        sampled = sampled.sample(n=sample_size, random_state=seed)
    return sampled.reset_index(drop=True)


def _synthetic_big5_sample(app_config: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construye una base sintética cuando los datos reales no están disponibles."""
    rng = np.random.default_rng(int(app_config.project["random_seed"]))
    n = int(app_config.data["sample_size"])
    theta = rng.normal(0, 1, size=n)
    data: dict[str, Any] = {}
    factor_groups = resolve_factor_groups(app_config.psychometrics)
    items = flatten_factor_groups(factor_groups)
    reverse_items = set(resolve_reverse_items(app_config.psychometrics, factor_groups))
    for idx, item in enumerate(items):
        noise = rng.normal(0, 0.9, size=n)
        raw = theta + noise + ((idx % 3) - 1) * 0.15
        bins = np.quantile(raw, [0.2, 0.4, 0.6, 0.8])
        scores = np.digitize(raw, bins) + 1
        if item in reverse_items:
            scores = 6 - scores
        data[item] = scores.astype(int)

    genders = rng.choice(["1", "2", "3"], size=n, p=[0.47, 0.50, 0.03])
    ages = rng.integers(18, 66, size=n)
    countries = rng.choice(["CO", "MX", "AR", "ES", "CL"], size=n)

    df = pd.DataFrame(data)
    df["gender"] = genders
    df["age"] = ages
    df["country"] = countries
    df["fuente_origen"] = "respaldo_sintetico"
    meta = {
        "estado": "respaldo_sintetico",
        "advertencia": "No se pudo descargar Open Psychometrics; se usa una muestra sintética solo para demostración.",
    }
    return df, meta


def prepare_openpsychometrics_sample(app_config: Any) -> dict[str, Any]:
    """Devuelve la base lista para análisis y su metadata de procedencia."""
    root = app_config.root_dir
    zip_path = root / app_config.data.get("cache_dir", "datos/crudos") / "big5.zip"
    external_dir = root / "datos" / "externos"
    csv_path = external_dir / "base_big5.csv"
    seccion_extraversion_path = external_dir / "base_big5_extraversion.csv"
    processed_path = root / "datos" / "procesados" / "muestra_big5_extraversion.csv"

    df: pd.DataFrame
    metadata: dict[str, Any] = {}
    if csv_path.exists():
        try:
            df = load_big5(csv_path)
            metadata["fuente"] = "openpsychometrics_cache_csv"
            metadata["descarga"] = {"estado": "omitida_por_cache_csv", "ruta": str(csv_path)}
        except Exception as exc:
            metadata["advertencia_cache"] = str(exc)
            download_meta = download_big5(app_config.data["openpsychometrics_big5_url"], zip_path)
            metadata["descarga"] = download_meta
            if download_meta["estado"] == "descargado":
                extract_meta = extract_big5_zip(zip_path, external_dir)
                metadata["extraccion"] = extract_meta
                try:
                    df = load_big5(Path(extract_meta["ruta_csv"]))
                    metadata["fuente"] = "openpsychometrics"
                except Exception as inner_exc:
                    df, synthetic_meta = _synthetic_big5_sample(app_config)
                    metadata["fuente"] = synthetic_meta["estado"]
                    metadata["advertencia"] = str(inner_exc)
            else:
                df, synthetic_meta = _synthetic_big5_sample(app_config)
                metadata["fuente"] = synthetic_meta["estado"]
                metadata["advertencia"] = synthetic_meta["advertencia"]
    elif zip_path.exists():
        extract_meta = extract_big5_zip(zip_path, external_dir)
        metadata["descarga"] = {"estado": "omitida_por_cache_zip", "ruta": str(zip_path)}
        metadata["extraccion"] = extract_meta
        try:
            df = load_big5(Path(extract_meta["ruta_csv"]))
            metadata["fuente"] = "openpsychometrics_cache_zip"
        except Exception as exc:
            df, synthetic_meta = _synthetic_big5_sample(app_config)
            metadata["fuente"] = synthetic_meta["estado"]
            metadata["advertencia"] = str(exc)
    else:
        download_meta = download_big5(app_config.data["openpsychometrics_big5_url"], zip_path)
        metadata["descarga"] = download_meta
        if download_meta["estado"] == "descargado":
            extract_meta = extract_big5_zip(zip_path, external_dir)
            metadata["extraccion"] = extract_meta
            try:
                df = load_big5(Path(extract_meta["ruta_csv"]))
                metadata["fuente"] = "openpsychometrics"
            except Exception as exc:
                df, synthetic_meta = _synthetic_big5_sample(app_config)
                metadata["fuente"] = synthetic_meta["estado"]
                metadata["advertencia"] = str(exc)
        else:
            df, synthetic_meta = _synthetic_big5_sample(app_config)
            metadata["fuente"] = synthetic_meta["estado"]
            metadata["advertencia"] = synthetic_meta["advertencia"]

    factor_groups = resolve_factor_groups(app_config.psychometrics)
    items = flatten_factor_groups(factor_groups)
    reverse_items = resolve_reverse_items(app_config.psychometrics, factor_groups)
    columnas_contexto = [col for col in ["gender", "age", "country", "fuente_origen"] if col in df.columns]
    save_dataframe(df[items + columnas_contexto].copy(), seccion_extraversion_path)
    df = clean_likert_items(df, items)
    df = reverse_score_items(df, reverse_items)
    df = sample_adults(
        df,
        min_age=int(app_config.data["min_age"]),
        sample_size=int(app_config.data["sample_size"]),
        seed=int(app_config.project["random_seed"]),
    )
    if "age" in df.columns:
        df["age_group"] = pd.cut(
            df["age"],
            bins=[17, 25, 35, 50, 100],
            labels=["18-25", "26-35", "36-50", "51+"],
        ).astype(str)
    df["sum_score"] = df[items].sum(axis=1)
    for factor_code, factor_items in factor_groups.items():
        df[f"sum_score_{factor_code}"] = df[factor_items].sum(axis=1)
    save_dataframe(df, processed_path)
    metadata["ruta_seccion_extraversion"] = str(seccion_extraversion_path)
    metadata["items_analizados"] = items
    metadata["factor_groups"] = factor_groups
    metadata["reverse_items"] = reverse_items
    save_json(metadata, root / "datos" / "procesados" / "metadatos_muestra_big5.json")
    return {"data": df, "metadata": metadata}

