"""Construcción del reporte final en Markdown.

El reporte resume resultados y advertencias para que el usuario no tenga que
abrir archivo por archivo después de ejecutar el pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from fuente.catalogo_cinco_grandes import factor_label
from fuente.utilidades import save_markdown


MANDATORY_WARNINGS = [
    "Este ejemplo tiene fines pedagógicos y no constituye una prueba psicológica validada.",
    "Los resultados no deben usarse para tomar decisiones clínicas, educativas, laborales u organizacionales sobre personas.",
    "Este flujo no valida una prueba psicológica. Solo ilustra cómo la IA puede asistir etapas del desarrollo instrumental.",
    "Plausibilidad técnica no equivale a validez psicométrica.",
    "Generación automática no equivale a validez de contenido.",
    "Similitud semántica no equivale a evidencia estructural.",
    "Predicción no equivale a medición.",
    "Reducción de ítems no equivale a equivalencia psicométrica.",
    "Eficiencia adaptativa no equivale a uso justo.",
]


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Convierte una tabla a Markdown con un respaldo manual si hace falta."""
    if df.empty:
        return "_Sin datos disponibles._"
    try:
        return df.to_markdown(index=False)
    except Exception:
        headers = [str(col) for col in df.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in df.fillna("").astype(str).itertuples(index=False):
            lines.append("| " + " | ".join(list(row)) + " |")
        return "\n".join(lines)


def _build_ml_section(ml_results: dict[str, Any], importance_df: pd.DataFrame) -> str:
    """Renderiza la sección ML para modo simple o multi-factor."""
    if ml_results.get("mode") == "multi_factor":
        factor_df = pd.DataFrame(ml_results["summary"].get("factores", []))
        return (
            "Se entrenó una versión corta por factor del constructo configurado.\n\n"
            "Resumen por factor:\n\n"
            f"{_df_to_markdown(factor_df)}\n\n"
            "Importancia por permutación:\n\n"
            f"{_df_to_markdown(importance_df)}"
        )

    summary = ml_results["summary"]
    return f"""- Mejor modelo: {summary["mejor_modelo"]}
- Objetivo usado: {summary["objetivo_usado"]}
- Ítems seleccionados: {", ".join(summary["items_seleccionados"])}
- RMSE: {summary["rmse"]}
- MAE: {summary["mae"]}
- R²: {summary["r2"]}
- Correlación observada-predicha: {summary["correlacion"]}

Importancia por permutación:

{_df_to_markdown(importance_df)}"""


def _build_psychometric_decision_report(
    *,
    config: Any,
    construct_spec: dict[str, Any],
    generated_items: list[dict[str, Any]],
    psychometrics: dict[str, Any],
    ml_results: dict[str, Any],
    human_review_df: pd.DataFrame,
) -> str:
    """Construye un reporte accionable para revisión psicométrica."""
    item_df = pd.DataFrame(generated_items)
    review_df = human_review_df.copy() if not human_review_df.empty else pd.DataFrame()
    if not review_df.empty:
        review_df["prioridad_revision"] = review_df["decision_humana"].map({"descartar": 1, "editar": 2, "aceptar": 3}).fillna(4)
        review_df = review_df.sort_values(
            by=["prioridad_revision", "alineacion_constructo_embedding", "deseabilidad_social_llm"],
            ascending=[True, True, False],
        )

    top_review = (
        review_df[
            [
                "item_id",
                "faceta",
                "clave",
                "item",
                "alineacion_constructo_embedding",
                "deseabilidad_social_llm",
                "decision_humana",
                "comentario_humano",
            ]
        ].head(15)
        if not review_df.empty
        else pd.DataFrame()
    )

    factor_metrics = psychometrics.get("factor_metrics", {})
    psychometric_risks = pd.DataFrame(
        [
            {
                "factor": factor_code,
                "escala": factor_label(factor_code),
                "alfa_cronbach": payload.get("alfa_cronbach"),
                "items_baja_correlacion_item_total": ", ".join(payload.get("items_baja_correlacion_item_total", [])) or "Ninguno",
                "senal_revision": "revisar" if float(payload.get("alfa_cronbach", 0) or 0) < 0.75 else "estable_preliminar",
            }
            for factor_code, payload in factor_metrics.items()
        ]
    )

    construct_warning = ""
    requested_construct = str(config.project["construct"]).strip()
    interpreted_construct = str(construct_spec.get("constructo", "")).strip()
    if interpreted_construct and interpreted_construct.lower() != requested_construct.lower():
        construct_warning = (
            f"- Advertencia de interpretación: la config pidió `{requested_construct}` pero el sistema devolvió `{interpreted_construct}`.\n"
        )

    ml_summary = (
        pd.DataFrame(ml_results["summary"].get("factores", []))
        if ml_results.get("mode") == "multi_factor"
        else pd.DataFrame([ml_results["summary"]])
    )

    return f"""# Reporte de decisión psicométrica: {config.project["construct"]}

## Propósito

Este artefacto resume la corrida desde la perspectiva de quien debe decidir si el banco de ítems puede pasar a edición, pilotaje o descarte.

## Hallazgos clave

- Constructo solicitado: `{requested_construct}`
- Constructo interpretado por el sistema: `{interpreted_construct or "No disponible"}`
- Número de facetas interpretadas: {len(construct_spec.get("facetas", []))}
- Ítems generados: {len(item_df)}
- Ítems con decisión `aceptar`: {int((review_df.get("decision_humana", pd.Series(dtype=str)) == "aceptar").sum()) if not review_df.empty else 0}
- Ítems con decisión `editar`: {int((review_df.get("decision_humana", pd.Series(dtype=str)) == "editar").sum()) if not review_df.empty else 0}
- Ítems con decisión `descartar`: {int((review_df.get("decision_humana", pd.Series(dtype=str)) == "descartar").sum()) if not review_df.empty else 0}
{construct_warning.rstrip()}

## Riesgos de interpretación

- Este ejemplo tiene fines pedagógicos y no constituye una prueba psicológica validada.
- Los resultados no deben usarse para tomar decisiones clínicas, educativas, laborales u organizacionales sobre personas.
- Este archivo prioriza decisiones; no sustituye juicio experto ni pilotaje.
- Una buena consistencia interna o buen desempeño ML no valida contenido ni equivalencia.
- Si el constructo interpretado por el modelo no coincide con el objetivo, la prioridad debe ser conceptual antes que estadística.

## Estado de los factores

{_df_to_markdown(psychometric_risks)}

## Ítems priorizados para revisión

{_df_to_markdown(top_review)}

## Resumen ML para forma corta

{_df_to_markdown(ml_summary)}

## Recomendación de decisión

1. Validar primero si la definición operativa y las facetas sí corresponden al constructo objetivo.
2. Editar o regenerar los ítems con baja alineación semántica antes de cualquier pilotaje.
3. Conservar como candidatos iniciales solo los ítems `aceptar`; usar los `editar` como banco de trabajo.
4. Usar resultados de IRT y ML solo después de cerrar la revisión conceptual y de contenido.
5. Si el objetivo era Big Five clásico, repetir la generación forzando explícitamente `E/N/A/C/O`.

## Archivos de apoyo recomendados

- `salidas/revision_semantica/cola_revision_humana.csv`
- `salidas/psicometria/metricas_factores.csv`
- `salidas/psicometria/parametros_irt.csv`
- `salidas/forma_corta_ml/metricas_modelo.json`
"""


def build_demo_report(
    config: Any,
    construct_spec: dict[str, Any],
    generated_items: list[dict[str, Any]],
    llm_review: list[dict[str, Any]],
    semantic_review: dict[str, Any],
    psychometrics: dict[str, Any],
    irt_results: dict[str, Any],
    ml_results: dict[str, Any],
) -> str:
    """Compone el informe final a partir de todas las salidas previas."""
    root = config.root_dir
    embedding_df = semantic_review["review_df"]
    llm_df = pd.DataFrame(llm_review)
    generated_df = pd.DataFrame(generated_items)
    human_review_path = root / "salidas" / "revision_semantica" / "cola_revision_humana.csv"
    human_review_df = pd.read_csv(human_review_path) if human_review_path.exists() else pd.DataFrame()
    kept_items = int((llm_df["preliminary_decision"] == "conservar").sum()) if not llm_df.empty else 0
    redundant_items = int(embedding_df["redundancy_flag"].sum()) if not embedding_df.empty else 0
    low_alignment = int((embedding_df["construct_alignment"] < float(config.embeddings["construct_alignment_min"])).sum())
    accepted_by_editorial_review = int((human_review_df.get("decision_humana", pd.Series(dtype=str)) == "aceptar").sum()) if not human_review_df.empty else 0
    edited_by_editorial_review = int((human_review_df.get("decision_humana", pd.Series(dtype=str)) == "editar").sum()) if not human_review_df.empty else 0
    discarded_by_editorial_review = int((human_review_df.get("decision_humana", pd.Series(dtype=str)) == "descartar").sum()) if not human_review_df.empty else 0
    importance_df = ml_results["importance_df"]
    error_by_group = ml_results["error_by_group"]
    report_error_df = error_by_group.copy()
    if not report_error_df.empty:
        large_groups = report_error_df[report_error_df["n"] >= 100]
        report_error_df = large_groups if not large_groups.empty else report_error_df.head(15)

    factor_metrics = psychometrics.get("factor_metrics", {})
    cargas_df = pd.DataFrame({"item": list(psychometrics["cargas_efa_un_factor"].keys()), "carga": list(psychometrics["cargas_efa_un_factor"].values())})
    psychometrics_table = pd.DataFrame(
        [
            {
                "factor": factor_code,
                "escala": factor_label(factor_code),
                "alfa_cronbach": payload.get("alfa_cronbach"),
                "metodo_efa": payload.get("metodo_efa"),
                "items_baja_correlacion_item_total": ", ".join(payload.get("items_baja_correlacion_item_total", [])) or "Ninguno",
            }
            for factor_code, payload in factor_metrics.items()
        ]
    )
    ml_section = _build_ml_section(ml_results, importance_df)

    report = f"""# Informe demo: {config.project["construct"]}

## Propósito

Este laboratorio demuestra un flujo asistido por IA para la construcción didáctica de una mini escala de personalidad centrada en {config.project["construct"]}. El objetivo es pedagógico y metodológico, no aplicado.

## Advertencias obligatorias

{chr(10).join(f"- {warning}" for warning in MANDATORY_WARNINGS)}

## Configuración del experimento

- Constructo: {config.project["construct"]}
- Idioma: {config.project["language"]}
- Formato de respuesta: {config.project["response_format"]}
- Ítems generados: {len(generated_items)}
- Modelo LLM configurado: {config.llm["model_name"]}
- Modelo de embeddings: {config.embeddings["model_name"]}

## Especificación del constructo

- Definición operacional: {construct_spec.get("definicion_operacional", "No disponible")}
- Número de facetas: {len(construct_spec.get("facetas", []))}

## Generación y revisión de ítems

- Ítems generados: {len(generated_df)}
- Ítems con decisión preliminar `conservar`: {kept_items}
- Ítems con posible redundancia: {redundant_items}
- Ítems con baja alineación semántica: {low_alignment}
- Revisión editorial cerrada: {len(human_review_df) if not human_review_df.empty else 0} ítems
- Decisión editorial `aceptar`: {accepted_by_editorial_review}
- Decisión editorial `editar`: {edited_by_editorial_review}
- Decisión editorial `descartar`: {discarded_by_editorial_review}

Primeros 5 ítems:

{_df_to_markdown(generated_df[["item_id", "faceta", "clave", "item"]].head(5))}

## Datos abiertos y psicometría básica

- Fuente principal de datos: {config.data["openpsychometrics_big5_url"]}
- n analizado: {psychometrics["n"]}
- Factores analizados: {", ".join(psychometrics.get("factores_analizados", []))}

Resumen por factor:

{_df_to_markdown(psychometrics_table if not psychometrics_table.empty else cargas_df)}

Cargas factoriales del factor principal:

{_df_to_markdown(cargas_df)}

## IRT opcional

- Estado: {irt_results["estado"]}
- Detalle: {irt_results["detalle"]}

## ML para versión corta

{ml_section}

## Auditoría mínima de equidad

{_df_to_markdown(report_error_df) if not error_by_group.empty else "No hubo variables de agrupación suficientes para esta revisión pedagógica."}

## Discusión crítica

La IA resultó útil para proponer borradores de ítems, estandarizar una primera rúbrica y priorizar la revisión humana. Sin embargo, ninguna de estas salidas constituye evidencia suficiente de validez de contenido, estructura interna o equivalencia entre formas.

La comparación semántica con un banco abierto puede orientar el análisis de cobertura y redundancia, pero no sustituye ni el juicio experto ni el pilotaje empírico. Del mismo modo, un modelo predictivo que recupere bien el puntaje total o un theta aproximado no demuestra que una versión corta mida el mismo constructo con la misma calidad.

## Archivos generados

- `salidas/items_generados/items_generados.json`
- `salidas/items_generados/items_generados.csv`
- `salidas/revision_semantica/revision_llm_items.csv`
- `salidas/revision_semantica/revision_embeddings_items.csv`
- `salidas/revision_semantica/cola_revision_humana.csv`
- `salidas/psicometria/metricas_clasicas.json`
- `salidas/psicometria/cargas_afe.csv`
- `salidas/psicometria/parametros_irt.csv`
- `salidas/forma_corta_ml/metricas_modelo.json`
- `salidas/forma_corta_ml/forma_corta_seleccionada.csv`
- `salidas/forma_corta_ml/error_por_grupo.csv`
- `salidas/reportes/informe_demo.md`
"""
    output_path = root / config.report["output_path"]
    save_markdown(report, output_path)
    decision_report = _build_psychometric_decision_report(
        config=config,
        construct_spec=construct_spec,
        generated_items=generated_items,
        psychometrics=psychometrics,
        ml_results=ml_results,
        human_review_df=human_review_df,
    )
    save_markdown(decision_report, root / "salidas" / "reportes" / "informe_decision_psicometrica.md")
    return report

