"""Punto de entrada principal del laboratorio.

Este archivo existe para que una persona pueda ejecutar todo el flujo con un
solo comando. La idea es que aquí se vea, de arriba hacia abajo, el orden de
las etapas del proyecto sin tener que leer los detalles internos de cada
módulo.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fuente.configuracion import load_config, seed_everything
from fuente.entorno_ejecucion import bootstrap_runtime_env
from fuente.utilidades import ensure_project_dirs


def parse_args() -> argparse.Namespace:
    """Lee los argumentos de línea de comandos.

    Aunque hoy solo usamos `--config`, dejamos esta función separada para que
    sea fácil agregar más opciones en el futuro sin ensuciar `main()`.
    """
    parser = argparse.ArgumentParser(description="Ejecuta el flujo didáctico de psicometría asistida por IA.")
    parser.add_argument(
        "--config",
        type=str,
        default="configuraciones/config_extraversion.yaml",
        help="Ruta al archivo YAML de configuración.",
    )
    return parser.parse_args()


def main() -> None:
    """Orquesta el flujo completo, de punta a punta.

    El orden general es:
    1. preparar entorno y configuración;
    2. generar especificación e ítems;
    3. revisar semántica y cargar datos abiertos;
    4. calcular psicometría clásica e IRT;
    5. entrenar modelos ML;
    6. construir el reporte final.
    """
    args = parse_args()
    config = load_config(args.config)
    ensure_project_dirs(config.root_dir)
    bootstrap_runtime_env(config.root_dir, config)
    seed_everything(int(config.project["random_seed"]))

    # Importamos estos módulos aquí para que el runtime ya esté preparado
    # antes de cargar dependencias pesadas como R, Torch o SentenceTransformers.
    from fuente.generacion_items_llm import generate_construct_specification, generate_candidate_items
    from fuente.revision_items_llm import review_generated_items
    from fuente.cargador_openpsychometrics import prepare_openpsychometrics_sample
    from fuente.psicometria_basica import run_classical_psychometrics
    from fuente.constructor_reportes import build_demo_report
    from fuente.filtro_semantico import run_semantic_screening
    from fuente.puente_irt_r import run_optional_irt
    from fuente.forma_corta_ml import run_ml_shortform_pipeline

    construct_spec = generate_construct_specification(config)
    generated_items = generate_candidate_items(config, construct_spec)
    llm_review = review_generated_items(config, construct_spec, generated_items)
    dataset_bundle = prepare_openpsychometrics_sample(config)
    semantic_review = run_semantic_screening(config, construct_spec, generated_items, dataset_bundle)
    psychometrics = run_classical_psychometrics(config, dataset_bundle)
    irt_results = run_optional_irt(config, dataset_bundle)
    ml_results = run_ml_shortform_pipeline(config, dataset_bundle, irt_results)
    build_demo_report(
        config=config,
        construct_spec=construct_spec,
        generated_items=generated_items,
        llm_review=llm_review,
        semantic_review=semantic_review,
        psychometrics=psychometrics,
        irt_results=irt_results,
        ml_results=ml_results,
    )

    print("Flujo completado.")
    print(f"Informe: {Path(config.report['output_path']).resolve()}")


if __name__ == "__main__":
    main()

