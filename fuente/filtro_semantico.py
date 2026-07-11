"""Revisión semántica por embeddings y comparación con banco abierto.

Esta fase conecta los ítems generados con:
- la definición del constructo,
- la similitud entre ítems,
- los ítems de referencia E1-E10 del codebook de Open Psychometrics.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

from fuente.catalogo_cinco_grandes import IPIP_SPANISH, flatten_factor_groups, resolve_factor_groups
from fuente.utilidades_huggingface import resolve_hf_model, resolve_hf_token
from fuente.entorno_ejecucion import preload_torch_if_available
_TORCH_PRELOAD_STATUS = preload_torch_if_available()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fuente.utilidades import normalize_text, save_dataframe, save_json

def _embed_texts(texts: list[str], model_name: str) -> tuple[np.ndarray, str, str | None]:
    """Genera embeddings usando la mejor opción disponible en el entorno.

    Orden de preferencia:
    1. `sentence-transformers` local;
    2. `huggingface_inference`;
    3. TF-IDF como respaldo.
    """
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return embeddings, "sentence_transformers", None
    except Exception as exc:
        local_error = str(exc)
        offline_mode = os.environ.get("HF_HUB_OFFLINE", "").strip() == "1" or os.environ.get("TRANSFORMERS_OFFLINE", "").strip() == "1"
        if offline_mode:
            from sklearn.feature_extraction.text import TfidfVectorizer

            tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            matrix = tfidf.fit_transform(texts)
            return matrix.toarray(), "tfidf_fallback_offline", f"local={local_error} | remote=skipped_offline_mode"
        try:
            from huggingface_hub import InferenceClient

            target_model = resolve_hf_model(
                model_name,
                "PSYCHOMETRICS_EMBEDDINGS_HF_MODEL",
                "PSYCHOMETRICS_HF_MODEL_ID",
            )
            token = resolve_hf_token("PSYCHOMETRICS_HF_TOKEN")
            client = InferenceClient(model=target_model, token=token or None)
            vectors = [np.asarray(client.feature_extraction(text), dtype=float) for text in texts]
            matrix = np.vstack(vectors)
            return matrix, "huggingface_inference", local_error
        except Exception as remote_exc:
            from sklearn.feature_extraction.text import TfidfVectorizer

            tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            matrix = tfidf.fit_transform(texts)
            return matrix.toarray(), "tfidf_fallback", f"local={local_error} | remote={remote_exc}"


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Calcula similitud coseno sin depender de `sklearn`."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    a_safe = a / np.clip(a_norm, 1e-12, None)
    b_safe = b / np.clip(b_norm, 1e-12, None)
    return a_safe @ b_safe.T


def _extract_reference_ipip_items(app_config: Any) -> list[dict[str, str]]:
    """Extrae y traduce los ítems E1-E10 de referencia desde el codebook."""
    root = app_config.root_dir
    codebook_path = root / "datos" / "externos" / "codigo_big5.txt"
    configured_items = set(flatten_factor_groups(resolve_factor_groups(app_config.psychometrics)))
    references: list[dict[str, str]] = []
    if codebook_path.exists():
        text = codebook_path.read_text(encoding="utf-8", errors="ignore")
        pattern = re.compile(r"^([ENACO](?:10|[1-9]))\t(.+)$", re.MULTILINE)
        for item_id, english_text in pattern.findall(text):
            if configured_items and item_id not in configured_items:
                continue
            references.append(
                {
                    "item_id": item_id,
                    "item_en": english_text.strip(),
                    "item": IPIP_SPANISH.get(item_id, english_text.strip()),
                }
            )
    if references:
        return references

    items = flatten_factor_groups(resolve_factor_groups(app_config.psychometrics))
    references: list[dict[str, str]] = []
    for item in items:
        references.append(
            {
                "item_id": item,
                "item_en": f"Open reference item {item}",
                "item": IPIP_SPANISH.get(item, f"Referencia abierta {item} del banco BIG5/IPIP."),
            }
        )
    return references


def run_semantic_screening(
    app_config: Any,
    construct_spec: dict[str, Any],
    generated_items: list[dict[str, Any]],
    dataset_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Ejecuta la revisión semántica completa y exporta resultados."""
    root = app_config.root_dir
    facet_text = " ".join(
        " ".join(
            [
                facet.get("nombre", ""),
                facet.get("descripcion", ""),
                " ".join(facet.get("conductas_observables", [])),
            ]
        )
        for facet in construct_spec.get("facetas", [])
    )
    construct_definition = " ".join(
        [
            construct_spec.get("constructo", ""),
            construct_spec.get("definicion_operacional", construct_spec["constructo"]),
            facet_text,
        ]
    )
    item_texts = [item["item"] for item in generated_items]
    reference_items = _extract_reference_ipip_items(app_config)
    reference_texts = [item["item"] for item in reference_items]
    all_texts = [construct_definition] + item_texts + reference_texts

    embeddings, embedding_mode, embedding_error = _embed_texts(all_texts, app_config.embeddings["model_name"])
    construct_vec = embeddings[0:1]
    item_vecs = embeddings[1 : 1 + len(item_texts)]
    ref_vecs = embeddings[1 + len(item_texts) :]
    alignment_scores = _cosine_similarity(item_vecs, construct_vec).reshape(-1)
    item_sim_matrix = _cosine_similarity(item_vecs, item_vecs)
    ipip_sim_matrix = _cosine_similarity(item_vecs, ref_vecs)

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(generated_items):
        sim_row = item_sim_matrix[idx].copy()
        sim_row[idx] = -1
        max_other = float(sim_row.max()) if len(sim_row) else 0.0
        closest_ref_idx = int(ipip_sim_matrix[idx].argmax())
        closest_ref = reference_items[closest_ref_idx]
        recommendation = "conservar_para_revision_humana"
        if alignment_scores[idx] < float(app_config.embeddings["construct_alignment_min"]):
            recommendation = "revisar_o_descartar"
        elif max_other > float(app_config.embeddings["redundancy_threshold"]):
            recommendation = "revisar_redundancia"

        rows.append(
            {
                "item_id": item["item_id"],
                "item": item["item"],
                "facet": item["faceta"],
                "construct_alignment": round(float(alignment_scores[idx]), 4),
                "max_similarity_with_other_item": round(max_other, 4),
                "redundancy_flag": bool(max_other > float(app_config.embeddings["redundancy_threshold"])),
                "closest_ipip_item": closest_ref["item_id"],
                "closest_ipip_item_text": closest_ref["item"],
                "similarity_to_ipip": round(float(ipip_sim_matrix[idx, closest_ref_idx]), 4),
                "recommendation": recommendation,
            }
        )

    review_df = pd.DataFrame(rows)
    save_dataframe(_translate_embedding_review_df(review_df), root / "salidas" / "revision_semantica" / "revision_embeddings_items.csv")
    save_json(
        {
            "embedding_mode": embedding_mode,
            "model_name": app_config.embeddings["model_name"],
            "embedding_error": embedding_error,
            "reference_source": "BIG5_codebook_E_items",
            "torch_preload_status": {"ok": _TORCH_PRELOAD_STATUS[0], "error": _TORCH_PRELOAD_STATUS[1]},
        },
        root / "salidas" / "revision_semantica" / "traza_embeddings.json",
    )
    _save_redundancy_figure(item_sim_matrix, generated_items, root / "salidas" / "figuras" / "mapa_calor_redundancia_items.png")
    _build_human_review_queue(app_config, generated_items, review_df)
    return {"review_df": review_df, "embedding_mode": embedding_mode}


def _build_human_review_queue(app_config: Any, generated_items: list[dict[str, Any]], embedding_df: pd.DataFrame) -> None:
    """Construye la cola de revisión humana uniendo todas las señales disponibles."""
    root = app_config.root_dir
    llm_review_path = root / "salidas" / "revision_semantica" / "revision_llm_items.csv"
    queue_path = root / "salidas" / "revision_semantica" / "cola_revision_humana.csv"
    llm_df = pd.read_csv(llm_review_path)
    items_df = pd.DataFrame(generated_items)
    for frame in [llm_df, items_df, embedding_df]:
        if "item_id" in frame.columns:
            frame["item_id"] = frame["item_id"].astype(str)
    queue = (
        items_df.merge(llm_df, on="item_id", how="left")
        .merge(embedding_df, on=["item_id", "item"], how="left")
        .rename(
            columns={
                "faceta": "faceta",
                "claridad": "claridad_llm",
                "alineacion_constructo": "alineacion_llm",
                "lenguaje_potencialmente_sesgado": "sesgo_llm",
                "deseabilidad_social_probable": "deseabilidad_social_llm",
                "decision_preliminar": "decision_preliminar_llm",
            }
        )
    )
    queue = queue[
        [
            "item_id",
            "item",
            "faceta",
            "clave",
            "claridad_llm",
            "alineacion_llm",
            "sesgo_llm",
            "deseabilidad_social_llm",
            "construct_alignment",
            "redundancy_flag",
            "closest_ipip_item",
            "closest_ipip_item_text",
            "decision_preliminar_llm",
        ]
    ].copy()
    queue = queue.rename(
        columns={
            "construct_alignment": "alineacion_constructo_embedding",
            "redundancy_flag": "bandera_redundancia",
            "closest_ipip_item": "item_ipip_mas_cercano",
            "closest_ipip_item_text": "texto_item_ipip_mas_cercano",
        }
    )
    queue = _merge_existing_human_decisions(queue, queue_path)
    decision_payload = queue.apply(_resolve_human_review_fields, axis=1, result_type="expand")
    queue["decision_humana"] = decision_payload["decision_humana"]
    queue["comentario_humano"] = decision_payload["comentario_humano"]
    queue["origen_revision_humana"] = decision_payload["origen_revision_humana"]
    save_dataframe(queue, queue_path)
    save_json(
        {
            "items_totales": int(len(queue)),
            "decisiones_completadas": int(queue["decision_humana"].astype(str).str.strip().ne("").sum()),
            "origenes": queue["origen_revision_humana"].value_counts(dropna=False).to_dict(),
        },
        root / "salidas" / "revision_semantica" / "traza_revision_humana.json",
    )


def _merge_existing_human_decisions(queue: pd.DataFrame, queue_path: Path) -> pd.DataFrame:
    """Preserva decisiones humanas previas si el archivo ya existía."""
    if not queue_path.exists():
        queue["decision_humana"] = ""
        queue["comentario_humano"] = ""
        return queue

    previous = pd.read_csv(queue_path)
    queue["item_id"] = queue["item_id"].astype(str)
    if "item_id" in previous.columns:
        previous["item_id"] = previous["item_id"].astype(str)
    if "item" in previous.columns:
        previous["item"] = previous["item"].astype(str)
    queue["item"] = queue["item"].astype(str)
    keep_columns = [col for col in ["item_id", "item", "decision_humana", "comentario_humano"] if col in previous.columns]
    if not {"item_id", "item", "decision_humana"}.issubset(set(keep_columns)):
        queue["decision_humana"] = ""
        queue["comentario_humano"] = ""
        return queue

    merged = queue.merge(previous[keep_columns], on=["item_id", "item"], how="left")
    merged["decision_humana"] = merged.get("decision_humana", "").fillna("")
    merged["comentario_humano"] = merged.get("comentario_humano", "").fillna("")
    return merged


def _resolve_human_review_fields(row: pd.Series) -> pd.Series:
    """Cierra la cola con una adjudicación editorial reproducible si aún está vacía."""
    existing_decision = str(row.get("decision_humana", "")).strip()
    existing_comment = str(row.get("comentario_humano", "")).strip()
    if existing_decision:
        return pd.Series(
            {
                "decision_humana": existing_decision,
                "comentario_humano": existing_comment,
                "origen_revision_humana": "preservada",
            }
        )

    alignment = float(row.get("alineacion_constructo_embedding", 0.0) or 0.0)
    desirability = int(row.get("deseabilidad_social_llm", 0) or 0)
    clarity = int(row.get("claridad_llm", 0) or 0)
    redundancy = bool(row.get("bandera_redundancia", False))
    bias_flag = bool(row.get("sesgo_llm", False))

    reasons: list[str] = []
    if clarity < 4:
        reasons.append("claridad insuficiente para conservar sin edición")
    if alignment < 0.35:
        reasons.append("alineación semántica baja con el constructo")
    if redundancy:
        reasons.append("posible redundancia con otro ítem candidato")
    if desirability >= 4:
        reasons.append("deseabilidad social que conviene matizar")
    if bias_flag:
        reasons.append("posible sesgo de redacción")

    if clarity <= 2 or (alignment < 0.20 and bias_flag):
        decision = "descartar"
        comment = "Se descarta en la revisión editorial por problemas sustantivos: " + "; ".join(reasons) + "."
    elif reasons:
        decision = "editar"
        comment = "Se mantiene solo como borrador y requiere edición antes de cualquier pilotaje: " + "; ".join(reasons) + "."
    else:
        decision = "aceptar"
        comment = "Se acepta como candidato didáctico para pilotaje interno; no sustituye juicio psicométrico experto."

    return pd.Series(
        {
            "decision_humana": decision,
            "comentario_humano": comment,
            "origen_revision_humana": "adjudicacion_editorial_automatica",
        }
    )


def _save_redundancy_figure(sim_matrix: np.ndarray, generated_items: list[dict[str, Any]], path: Path) -> None:
    """Guarda un mapa de calor con la similitud entre ítems generados."""
    labels = [item["item_id"] for item in generated_items]
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(sim_matrix, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title("Similitud entre items generados")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _translate_embedding_review_df(df: pd.DataFrame) -> pd.DataFrame:
    """Traduce nombres de columnas para la salida final al usuario."""
    translated = df.rename(
        columns={
            "facet": "faceta",
            "construct_alignment": "alineacion_constructo",
            "max_similarity_with_other_item": "similitud_maxima_con_otro_item",
            "redundancy_flag": "bandera_redundancia",
            "closest_ipip_item": "item_ipip_mas_cercano",
            "closest_ipip_item_text": "texto_item_ipip_mas_cercano",
            "similarity_to_ipip": "similitud_con_ipip",
            "recommendation": "recomendacion",
        }
    )
    return translated

