"""Revisión inicial de ítems usando una rúbrica asistida por LLM.

Esta etapa no "valida" el instrumento. Solo ayuda a filtrar borradores antes
de la revisión humana.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from fuente.generacion_items_llm import LLMBackend
from fuente.utilidades import load_text, normalize_text, save_dataframe, save_json, utc_now_iso


def _mock_review_item(item: dict[str, Any], construct_spec: dict[str, Any]) -> dict[str, Any]:
    """Evalúa un ítem con reglas simples cuando no hay juez LLM real."""
    text = normalize_text(item["item"])
    clarity = 5 if len(text.split()) <= 18 else 4
    alignment = 5 if any(token in text for token in ["convers", "social", "grupo", "gente", "reun"]) else 4
    double_statement = " y " in text and "," in text
    biased_language = any(token in text for token in ["normal", "superior", "inferior"])
    social_desirability = 4 if any(token in text for token in ["disfruto", "energía", "anim"]) else 3
    requires_human = social_desirability >= 4 or biased_language or double_statement
    comment = (
        "Item claro para revisión humana."
        if not requires_human
        else "Item usable como borrador, pero conviene revisar deseabilidad social o matices contextuales."
    )
    return {
        "item_id": item["item_id"],
        "claridad": clarity,
        "alineacion_constructo": alignment,
        "doble_enunciado": bool(double_statement),
        "lenguaje_potencialmente_sesgado": bool(biased_language),
        "deseabilidad_social_probable": social_desirability,
        "requiere_revision_humana": requires_human,
        "comentario": comment,
    }


def review_generated_items(
    app_config: Any,
    construct_spec: dict[str, Any],
    generated_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Revisa cada ítem candidato y exporta la evaluación en formatos legibles."""
    root = app_config.root_dir
    prompt_path = root / "indicaciones" / "prompt_revision_items.txt"
    prompt_text = load_text(prompt_path, default="Evalua el item con una rubrica JSON.")
    llm = LLMBackend(app_config.llm)

    reviews: list[dict[str, Any]] = []
    for item in generated_items:
        fallback = _mock_review_item(item, construct_spec)
        prompt = prompt_text.format(
            construct_definition=construct_spec.get("definicion_operacional", ""),
            item_text=item["item"],
            facet=item["faceta"],
        )
        result = llm.generate_json(prompt, fallback=fallback)
        if not isinstance(result, dict):
            result = fallback
        result = {**fallback, **result}
        result["item_id"] = item["item_id"]
        result["preliminary_decision"] = _preliminary_decision(result)
        reviews.append(result)

    save_json(_translate_review_records(reviews), root / "salidas" / "revision_semantica" / "revision_llm_items.json")
    save_dataframe(pd.DataFrame(_translate_review_records(reviews)), root / "salidas" / "revision_semantica" / "revision_llm_items.csv")
    save_json(
        {
            "provider": app_config.llm.get("provider", "mock_llm"),
            "model_name": app_config.llm.get("model_name", "mock_llm"),
            "temperature": float(app_config.llm.get("temperature", 0.2)),
            "prompt_path": str(prompt_path),
            "prompt_text": prompt_text,
            "created_at": utc_now_iso(),
            "mode": llm.active_mode,
        },
        root / "salidas" / "revision_semantica" / "traza_revision_llm_items.json",
    )
    return reviews


def _preliminary_decision(review: dict[str, Any]) -> str:
    """Convierte la rúbrica en una decisión preliminar simple."""
    keep = (
        int(review.get("claridad", 0)) >= 4
        and int(review.get("alineacion_constructo", 0)) >= 4
        and not bool(review.get("doble_enunciado", False))
        and not bool(review.get("lenguaje_potencialmente_sesgado", False))
    )
    if keep and int(review.get("deseabilidad_social_probable", 0)) < 4:
        return "conservar"
    return "revision_humana"


def _translate_review_records(reviews: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepara la salida final con nombres de campos en español."""
    translated: list[dict[str, Any]] = []
    for row in reviews:
        translated.append(
            {
                "item_id": row["item_id"],
                "claridad": row["claridad"],
                "alineacion_constructo": row["alineacion_constructo"],
                "doble_enunciado": row["doble_enunciado"],
                "lenguaje_potencialmente_sesgado": row["lenguaje_potencialmente_sesgado"],
                "deseabilidad_social_probable": row["deseabilidad_social_probable"],
                "requiere_revision_humana": row["requiere_revision_humana"],
                "comentario": row["comentario"],
                "decision_preliminar": row["preliminary_decision"],
            }
        )
    return translated

