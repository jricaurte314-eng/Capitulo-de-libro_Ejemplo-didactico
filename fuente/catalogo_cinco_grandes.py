"""Catálogo mínimo de apoyo para trabajar con Open Psychometrics Big Five."""

from __future__ import annotations

from typing import Any


BIG5_FACTOR_LABELS = {
    "E": "Extraversión",
    "N": "Neuroticismo",
    "A": "Amabilidad",
    "C": "Responsabilidad",
    "O": "Apertura",
}


BIG5_FACTOR_GROUPS = {
    factor: [f"{factor}{idx}" for idx in range(1, 11)]
    for factor in BIG5_FACTOR_LABELS
}


BIG5_REVERSE_ITEMS = [
    "E2", "E4", "E6", "E8", "E10",
    "N2", "N4",
    "A1", "A3", "A5", "A7",
    "C2", "C4", "C6", "C8",
    "O2", "O4", "O6",
]


IPIP_SPANISH = {
    "E1": "Soy el alma de la fiesta.",
    "E2": "No hablo mucho.",
    "E3": "Me siento cómodo entre otras personas.",
    "E4": "Suelo mantenerme en segundo plano.",
    "E5": "Inicio conversaciones.",
    "E6": "Tengo poco que decir.",
    "E7": "Hablo con muchas personas diferentes en las fiestas.",
    "E8": "No me gusta llamar la atención sobre mí mismo.",
    "E9": "No me molesta ser el centro de atención.",
    "E10": "Soy callado con personas desconocidas.",
}


def resolve_factor_groups(psychometrics_cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Resuelve la agrupación de factores desde config o usa una por defecto."""
    raw_groups = psychometrics_cfg.get("factor_groups") or {}
    if isinstance(raw_groups, dict) and raw_groups:
        groups: dict[str, list[str]] = {}
        for factor, items in raw_groups.items():
            normalized_factor = str(factor).strip().upper()
            normalized_items = [str(item).strip() for item in items or [] if str(item).strip()]
            if normalized_factor and normalized_items:
                groups[normalized_factor] = normalized_items
        if groups:
            return groups

    items = [str(item).strip() for item in psychometrics_cfg.get("items", []) if str(item).strip()]
    target_factor = str(psychometrics_cfg.get("target_factor", "E")).strip().upper() or "E"
    return {target_factor: items} if items else {"E": BIG5_FACTOR_GROUPS["E"]}


def flatten_factor_groups(factor_groups: dict[str, list[str]]) -> list[str]:
    """Concatena ítems preservando el orden de los grupos."""
    items: list[str] = []
    seen: set[str] = set()
    for group_items in factor_groups.values():
        for item in group_items:
            if item not in seen:
                items.append(item)
                seen.add(item)
    return items


def resolve_reverse_items(psychometrics_cfg: dict[str, Any], factor_groups: dict[str, list[str]]) -> list[str]:
    """Resuelve qué ítems deben invertirse."""
    explicit = [str(item).strip() for item in psychometrics_cfg.get("reverse_items", []) if str(item).strip()]
    if explicit:
        return explicit
    grouped_items = set(flatten_factor_groups(factor_groups))
    return [item for item in BIG5_REVERSE_ITEMS if item in grouped_items]


def factor_label(factor_code: str) -> str:
    """Devuelve una etiqueta amigable para un código de factor."""
    return BIG5_FACTOR_LABELS.get(str(factor_code).strip().upper(), str(factor_code).strip())


def is_big5_construct(value: object) -> bool:
    """Identifica si el constructo actual apunta al modelo Big Five."""
    normalized = str(value or "").strip().lower()
    return (
        normalized in {"big5", "big five", "cinco grandes", "grandes cinco"}
        or "big five" in normalized
        or "big5" in normalized
        or "e, n, a, c, o" in normalized
        or "extraversión" in normalized and "apertura" in normalized
    )
