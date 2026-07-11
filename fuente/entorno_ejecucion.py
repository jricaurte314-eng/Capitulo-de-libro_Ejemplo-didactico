"""Preparación del entorno de ejecución.

Este módulo intenta resolver problemas prácticos del runtime antes de que el
pipeline importe bibliotecas pesadas:

- variables de entorno opcionales desde archivos `.env`,
- configuración de Windows para Torch,
- configuración de R dentro de entornos Conda.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


DEFAULT_ENV_CANDIDATES = [
    ".env",
]


def bootstrap_runtime_env(root_dir: Path, app_config: Any | None = None) -> dict[str, Any]:
    """Inicializa el entorno del proceso actual.

    Devuelve un pequeño resumen útil para depuración, por ejemplo qué archivos
    `.env` fueron cargados.
    """
    loaded_files: list[str] = []
    configure_windows_ml_runtime()
    loaded_files.extend(load_optional_dotenvs(root_dir, app_config))
    return {
        "windows_runtime_configured": True,
        "loaded_env_files": loaded_files,
    }


def configure_windows_ml_runtime() -> None:
    """Aplica mitigaciones conocidas para bibliotecas de ML en Windows."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "TRUE")
    configure_conda_r_runtime()


def configure_conda_r_runtime() -> None:
    """Hace visible R instalado dentro del entorno Conda actual.

    Esto permite que `rpy2` encuentre `R_HOME` y las DLL de R sin depender de
    una instalación global del sistema.
    """
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if not conda_prefix:
        return

    r_home = Path(conda_prefix) / "Lib" / "R"
    if not r_home.exists():
        return

    os.environ.setdefault("R_HOME", str(r_home))
    path_entries = [
        str(r_home / "bin"),
        str(r_home / "bin" / "x64"),
        str(Path(conda_prefix) / "Library" / "bin"),
        str(Path(conda_prefix) / "Scripts"),
    ]
    current_path = os.environ.get("PATH", "")
    current_parts = current_path.split(os.pathsep) if current_path else []
    additions = [entry for entry in path_entries if entry and entry not in current_parts]
    if additions:
        os.environ["PATH"] = os.pathsep.join(additions + current_parts)


def load_optional_dotenvs(root_dir: Path, app_config: Any | None = None) -> list[str]:
    """Carga archivos `.env` opcionales si existen.

    Nunca sobreescribe variables ya definidas, porque el objetivo es completar
    la configuración, no romper un entorno que ya está funcionando.
    """
    try:
        from dotenv import load_dotenv
    except Exception:
        return []

    candidates: list[Path] = []
    candidates.extend([root_dir / ".env"])

    if app_config is not None:
        runtime_cfg = app_config.raw.get("runtime", {})
        for raw_path in runtime_cfg.get("dotenv_paths", []):
            path = Path(raw_path)
            if not path.is_absolute():
                path = root_dir / path
            candidates.append(path)

    seen: set[str] = set()
    loaded: list[str] = []
    for path in candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        if path.exists():
            load_dotenv(path, override=False)
            loaded.append(str(path))
    return loaded


def preload_torch_if_available() -> tuple[bool, str | None]:
    """Intenta importar Torch de forma controlada.

    Se usa sobre todo como prueba rápida para saber si el backend local de
    embeddings/LLM está disponible o si conviene caer a un respaldo.
    """
    configure_windows_ml_runtime()
    try:
        import torch  # noqa: F401

        return True, None
    except Exception as exc:
        return False, str(exc)
