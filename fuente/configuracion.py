"""Utilidades de configuración del proyecto.

Este módulo se encarga de:
1. leer el archivo YAML de configuración;
2. exponer una interfaz más cómoda para acceder a cada bloque;
3. fijar semillas aleatorias para que los resultados sean reproducibles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any

import numpy as np
import yaml


@dataclass
class AppConfig:
    """Contenedor ligero para la configuración del proyecto.

    En vez de pasar diccionarios crudos por todas partes, usamos esta clase para
    dejar más claro qué secciones existen y cómo acceder a ellas.
    """
    raw: dict[str, Any]
    root_dir: Path

    @property
    def project(self) -> dict[str, Any]:
        """Devuelve la sección `project` de la configuración."""
        return self.raw["project"]

    @property
    def llm(self) -> dict[str, Any]:
        """Devuelve la sección `llm` de la configuración."""
        return self.raw["llm"]

    @property
    def embeddings(self) -> dict[str, Any]:
        """Devuelve la sección `embeddings` de la configuración."""
        return self.raw["embeddings"]

    @property
    def data(self) -> dict[str, Any]:
        """Devuelve la sección `data` de la configuración."""
        return self.raw["data"]

    @property
    def psychometrics(self) -> dict[str, Any]:
        """Devuelve la sección `psychometrics` de la configuración."""
        return self.raw["psychometrics"]

    @property
    def ml(self) -> dict[str, Any]:
        """Devuelve la sección `ml` de la configuración."""
        return self.raw["ml"]

    @property
    def report(self) -> dict[str, Any]:
        """Devuelve la sección `report` de la configuración."""
        return self.raw["report"]

    @property
    def runtime(self) -> dict[str, Any]:
        """Devuelve la sección `runtime` o un diccionario vacío si no existe."""
        return self.raw.get("runtime", {})


def load_config(config_path: str | Path) -> AppConfig:
    """Carga y valida el archivo YAML principal.

    Si falta una sección importante, falla temprano para que el problema sea
    visible antes de comenzar el pipeline.
    """
    config_path = Path(config_path).resolve()
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    required_sections = [
        "project",
        "llm",
        "embeddings",
        "data",
        "psychometrics",
        "ml",
        "report",
    ]
    missing = [section for section in required_sections if section not in raw]
    if missing:
        raise ValueError(f"Missing config sections: {missing}")

    return AppConfig(raw=raw, root_dir=config_path.parent.parent.resolve())


def seed_everything(seed: int) -> None:
    """Fija semillas para hacer el flujo reproducible.

    Se intenta cubrir `random`, `numpy` y `torch`. Si `torch` no está
    disponible, el pipeline sigue sin fallar.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
