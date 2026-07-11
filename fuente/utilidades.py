"""Herramientas pequeñas compartidas por varios módulos.

Aquí viven funciones de apoyo que no pertenecen a una fase específica del
pipeline, por ejemplo guardar archivos, crear carpetas o normalizar texto.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


OUTPUT_DIRS = [
    "datos/crudos",
    "datos/intermedios",
    "datos/procesados",
    "datos/externos",
    "salidas/items_generados",
    "salidas/revision_semantica",
    "salidas/psicometria",
    "salidas/forma_corta_ml",
    "salidas/figuras",
    "salidas/reportes",
    "indicaciones",
    "fuente",
    "cuadernos",
]


def ensure_project_dirs(root_dir: Path) -> None:
    """Crea la estructura mínima de carpetas del proyecto si todavía no existe."""
    for rel in OUTPUT_DIRS:
        (root_dir / rel).mkdir(parents=True, exist_ok=True)


def utc_now_iso() -> str:
    """Devuelve la fecha y hora actual en formato ISO y en UTC."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def save_json(data: object, path: str | Path) -> None:
    """Guarda un objeto como JSON legible y con UTF-8."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


def save_markdown(text: str, path: str | Path) -> None:
    """Guarda texto Markdown en disco."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_dataframe(df: pd.DataFrame, path: str | Path, index: bool = False) -> None:
    """Exporta un DataFrame a CSV con codificación amigable para Excel."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")


def load_text(path: str | Path, default: str = "") -> str:
    """Carga un archivo de texto o devuelve un valor por defecto si no existe."""
    path = Path(path)
    if not path.exists():
        return default
    return path.read_text(encoding="utf-8")


def normalize_text(value: str) -> str:
    """Normaliza texto para comparaciones simples.

    Se usa para detectar duplicados y hacer comparaciones menos sensibles a
    espacios y mayúsculas.
    """
    return " ".join(str(value).strip().split()).lower()


def build_warning_block(lines: Iterable[str]) -> str:
    """Construye un bloque simple de advertencias en formato de lista Markdown."""
    clean_lines = [line.strip() for line in lines if str(line).strip()]
    return "\n".join(f"- {line}" for line in clean_lines)


def safe_float(value: object, digits: int = 4) -> float | None:
    """Convierte un valor a `float` redondeado, o devuelve `None` si no puede."""
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except Exception:
        return None

