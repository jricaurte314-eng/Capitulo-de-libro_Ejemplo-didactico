"""Funciones pequeñas para resolver configuración de Hugging Face.

La idea es concentrar en un solo lugar la lógica de búsqueda de tokens o
identificadores de modelo para no repetirla en varios módulos.
"""

from __future__ import annotations

import os


def _normalize(value: object) -> str:
    """Convierte cualquier valor a texto limpio y sin espacios sobrantes."""
    return str(value or "").strip()


def resolve_hf_token(*env_names: str) -> str:
    """Busca un token de Hugging Face en varias variables de entorno.

    Se revisan primero los nombres específicos recibidos y, como respaldo,
    `HF_TOKEN` y `HUGGINGFACE_HUB_TOKEN`.
    """
    ordered: list[str] = []
    for name in [*env_names, "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"]:
        normalized = _normalize(name)
        if normalized and normalized not in ordered:
            ordered.append(normalized)
    for name in ordered:
        value = _normalize(os.getenv(name))
        if value:
            return value
    return ""


def resolve_hf_model(default_model: str, *env_names: str) -> str:
    """Devuelve el modelo configurado por entorno o, si no existe, el modelo por defecto."""
    for name in env_names:
        value = _normalize(os.getenv(name))
        if value:
            return value
    return _normalize(default_model)
