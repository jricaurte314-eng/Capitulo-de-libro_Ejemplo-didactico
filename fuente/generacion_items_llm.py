"""Generación de especificación del constructo e ítems candidatos.

Este módulo mezcla dos ideas:
1. un backend LLM configurable;
2. un respaldo `mock_llm` para que el laboratorio siga funcionando incluso si
   el modelo local no está disponible.

La meta pedagógica aquí no es "probar" que los ítems son válidos, sino mostrar
cómo una IA puede proponer borradores trazables.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from fuente.catalogo_cinco_grandes import factor_label, is_big5_construct
from fuente.entorno_ejecucion import preload_torch_if_available
from fuente.utilidades import load_text, normalize_text, save_dataframe, save_json, utc_now_iso


FACET_LIBRARY = [
    {
        "nombre": "Sociabilidad",
        "descripcion": "Tendencia a buscar y disfrutar la interacción social.",
        "conductas_observables": [
            "Inicia conversaciones con facilidad",
            "Participa activamente en reuniones sociales",
        ],
        "riesgos_de_medicion": ["deseabilidad social", "sesgo cultural"],
    },
    {
        "nombre": "Asertividad social",
        "descripcion": "Disposición a expresarse con energía y tomar la palabra en grupo.",
        "conductas_observables": [
            "Expresa opiniones con soltura",
            "Toma la iniciativa en intercambios grupales",
        ],
        "riesgos_de_medicion": ["confusión con dominancia", "normas de género"],
    },
    {
        "nombre": "Búsqueda de estimulación",
        "descripcion": "Preferencia por ambientes activos, dinámicos o socialmente intensos.",
        "conductas_observables": [
            "Prefiere actividades con interacción frecuente",
            "Busca ambientes energéticos",
        ],
        "riesgos_de_medicion": ["dependencia del contexto", "edad y etapa vital"],
    },
    {
        "nombre": "Expresión positiva",
        "descripcion": "Tendencia a mostrar entusiasmo, energía y afecto positivo en interacción.",
        "conductas_observables": [
            "Se muestra animado al convivir con otros",
            "Comunica entusiasmo en contextos cotidianos",
        ],
        "riesgos_de_medicion": ["estado de ánimo transitorio", "diferencias culturales"],
    },
]


MOCK_ITEM_BANK = {
    "Extraversión": {
        "directa": [
            "Disfruto iniciar conversaciones con personas que acabo de conocer.",
            "Me siento cómodo acercándome a otros para empezar una charla.",
            "Suelo participar con gusto cuando hay oportunidad de conversar con otras personas.",
            "Me resulta agradable integrarme rápido cuando llego a un grupo nuevo.",
            "Encuentro estimulante compartir tiempo con varias personas a la vez.",
        ],
        "invertida": [
            "Prefiero mantenerme al margen cuando hay muchas personas hablando.",
            "Cuando no conozco a la gente, suelo evitar acercarme a conversar.",
            "En reuniones sociales, tiendo a quedarme aparte en lugar de integrarme.",
            "Si hay muchas personas conversando, prefiero observar antes que participar.",
            "Me cuesta sentirme a gusto al interactuar con personas nuevas.",
        ],
    },
    "Sociabilidad": {
        "directa": [
            "Disfruto iniciar conversaciones con personas que acabo de conocer.",
            "Me siento cómodo acercándome a otros para empezar una charla.",
            "Suelo participar con gusto cuando hay oportunidad de conversar con otras personas.",
            "Me resulta agradable integrarme rápido cuando llego a un grupo nuevo.",
            "Encuentro estimulante compartir tiempo con varias personas a la vez.",
        ],
        "invertida": [
            "Prefiero mantenerme al margen cuando hay muchas personas hablando.",
            "Cuando no conozco a la gente, suelo evitar acercarme a conversar.",
            "En reuniones sociales, tiendo a quedarme aparte en lugar de integrarme.",
            "Si hay muchas personas conversando, prefiero observar antes que participar.",
            "Me cuesta sentirme a gusto al interactuar con personas nuevas.",
        ],
    },
    "Asertividad social": {
        "directa": [
            "Tomo la palabra con facilidad cuando trabajo con otras personas.",
            "Suelo expresar mis ideas con seguridad en conversaciones grupales.",
            "Cuando estoy en grupo, me nace intervenir para aportar.",
            "Me resulta natural liderar una conversación cuando hace falta.",
            "Puedo expresar mi punto de vista sin mucha dificultad frente a otros.",
        ],
        "invertida": [
            "Evito hablar si no me preguntan directamente en una reunión.",
            "Prefiero guardar mis opiniones cuando la conversación es grupal.",
            "Me cuesta intervenir aunque tenga algo que aportar en una discusión.",
            "En grupo, suelo dejar que otros hablen primero y decidir después si participo.",
            "Cuando varias personas conversan, normalmente reduzco mi participación.",
        ],
    },
    "Búsqueda de estimulación": {
        "directa": [
            "Me siento con energía cuando participo en actividades grupales.",
            "Disfruto estar en ambientes activos y con bastante movimiento.",
            "Me atraen los contextos sociales donde ocurren muchas cosas al mismo tiempo.",
            "Suele entusiasmarme participar en planes con bastante interacción y dinamismo.",
            "Prefiero actividades con intercambio frecuente antes que ambientes demasiado tranquilos.",
        ],
        "invertida": [
            "Las situaciones sociales intensas me hacen querer retirarme pronto.",
            "Cuando un ambiente social se vuelve muy activo, prefiero apartarme.",
            "Los contextos con mucha interacción suelen agotarme rápidamente.",
            "Si una actividad social tiene demasiado movimiento, tiendo a perder interés.",
            "Evito planes donde hay mucha gente y demasiada estimulación al mismo tiempo.",
        ],
    },
    "Expresión positiva": {
        "directa": [
            "Suelo animarme cuando estoy rodeado de gente.",
            "Mi entusiasmo se nota cuando comparto con otras personas.",
            "En interacción con otros, tiendo a mostrar energía y buen ánimo.",
            "Transmito entusiasmo con facilidad cuando participo en actividades sociales.",
            "Cuando convivo con otras personas, normalmente me muestro expresivo y animado.",
        ],
        "invertida": [
            "Después de un encuentro social, casi siempre siento que hubiera preferido no participar.",
            "En situaciones sociales, me cuesta mostrar entusiasmo aunque la pase bien.",
            "Rara vez expreso energía positiva cuando estoy con otras personas.",
            "Aunque esté con gente, suelo mantener una actitud más reservada que entusiasta.",
            "En contextos sociales, normalmente evito mostrar demasiado entusiasmo.",
        ],
    },
    "Neuroticismo": {
        "directa": [
            "Me preocupa con facilidad que algo salga mal.",
            "Suelo sentir tensión cuando aparecen problemas inesperados.",
            "Me cuesta mantener la calma cuando la situación se complica.",
            "Los contratiempos pequeños pueden afectarme más de lo que quisiera.",
            "A veces me siento emocionalmente alterado por situaciones cotidianas.",
        ],
        "invertida": [
            "Mantengo la calma incluso cuando surgen dificultades imprevistas.",
            "Rara vez me siento desbordado por preocupaciones cotidianas.",
            "Suelo recuperarme rápido cuando algo me sale mal.",
            "Me resulta fácil conservar estabilidad emocional ante la presión.",
            "Los cambios inesperados no suelen alterarme demasiado.",
        ],
    },
    "Amabilidad": {
        "directa": [
            "Procuro tratar a los demás con consideración incluso cuando no estoy de acuerdo.",
            "Me resulta natural mostrar comprensión hacia otras personas.",
            "Suelo buscar formas de colaborar antes que entrar en conflicto.",
            "Tiendo a ser paciente con los errores de los demás.",
            "Me importa mantener un trato respetuoso en la convivencia diaria.",
        ],
        "invertida": [
            "Me cuesta ceder cuando otra persona piensa distinto a mí.",
            "Si alguien se equivoca, me resulta difícil reaccionar con paciencia.",
            "A menudo priorizo mi punto de vista por encima del acuerdo con otros.",
            "Cuando algo me molesta, me cuesta responder con tacto.",
            "No suelo preocuparme demasiado por cómo mis palabras afectan a otras personas.",
        ],
    },
    "Responsabilidad": {
        "directa": [
            "Organizo mis tareas para cumplir con lo que me propongo.",
            "Suelo terminar lo que empiezo aunque requiera esfuerzo sostenido.",
            "Me resulta importante mantener orden en mis actividades cotidianas.",
            "Acostumbro planificar antes de actuar cuando una tarea es importante.",
            "Cumplir plazos y compromisos es algo que tomo en serio.",
        ],
        "invertida": [
            "Me distraigo con facilidad y dejo tareas importantes para después.",
            "Con frecuencia actúo sin planear lo suficiente.",
            "Me cuesta mantener constancia cuando una actividad se vuelve rutinaria.",
            "A veces dejo pendientes sin cerrar aunque sean relevantes.",
            "No siempre logro sostener el orden en mis responsabilidades diarias.",
        ],
    },
    "Apertura": {
        "directa": [
            "Disfruto explorar ideas nuevas aunque al principio resulten poco familiares.",
            "Me interesa conocer perspectivas distintas a las que ya manejo.",
            "Siento curiosidad por aprender sobre temas variados.",
            "Suelo valorar experiencias que me hagan pensar de una manera diferente.",
            "Me atrae experimentar formas nuevas de hacer las cosas.",
        ],
        "invertida": [
            "Prefiero mantenerme en métodos conocidos antes que probar alternativas nuevas.",
            "No suelo interesarme mucho por ideas demasiado diferentes a las habituales.",
            "Me incomodan los cambios cuando implican experimentar algo nuevo.",
            "Rara vez busco actividades que amplíen mi manera de ver las cosas.",
            "Cuando algo funciona de una forma, prefiero no moverlo demasiado.",
        ],
    },
}


@dataclass
class LLMTrace:
    """Registro mínimo para documentar cómo se generó una salida LLM."""
    provider: str
    model_name: str
    temperature: float
    prompt_path: str
    prompt_text: str
    created_at: str
    mode: str


class LLMBackend:
    """Backend unificado para generación de texto estructurado.

    Internamente intenta usar un modelo local de Hugging Face. Si eso falla,
    cambia a un modo de respaldo.
    """
    def __init__(self, config: dict[str, Any]):
        """Inicializa el backend y activa el proveedor disponible más adecuado."""
        self.config = config
        self.provider = str(os.getenv("PSYCHOMETRICS_LLM_PROVIDER") or config.get("provider", "mock_llm")).strip()
        self.model_name = config.get("model_name", "mock-llm")
        self.temperature = float(config.get("temperature", 0.2))
        self.max_new_tokens = int(config.get("max_new_tokens", 1200))
        self.device = config.get("device", "auto")
        self._generator = None
        self._active_mode = "mock_llm"
        if self.provider == "huggingface_local":
            self._try_load_hf_pipeline()

    @property
    def active_mode(self) -> str:
        """Indica qué backend terminó usándose realmente."""
        return self._active_mode

    def _try_load_hf_pipeline(self) -> None:
        """Intenta cargar el pipeline local de Transformers."""
        try:
            preload_torch_if_available()
            from transformers import pipeline

            kwargs: dict[str, Any] = {
                "task": "text-generation",
                "model": self.model_name,
            }
            if self.device != "auto":
                kwargs["device"] = self.device
            self._generator = pipeline(**kwargs)
            self._active_mode = "huggingface_local"
        except Exception:
            self._generator = None
            self._active_mode = self.config.get("fallback_provider", "mock_llm")

    def generate_json(self, prompt: str, fallback: Any) -> Any:
        """Intenta generar JSON y, si algo falla, devuelve el respaldo recibido."""
        if self._generator is None:
            return fallback
        try:
            response = self._generator(
                prompt,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature,
                return_full_text=False,
            )
            text = response[0]["generated_text"].strip()
            return _extract_json_block(text)
        except Exception:
            return fallback

def _extract_json_block(text: str) -> Any:
    """Extrae el primer bloque JSON reconocible desde una salida de texto libre."""
    text = text.strip()
    if not text:
        raise ValueError("Empty LLM output.")
    start_list = text.find("[")
    start_obj = text.find("{")
    starts = [value for value in [start_list, start_obj] if value >= 0]
    if not starts:
        raise ValueError("No JSON block found.")
    start = min(starts)
    end = max(text.rfind("]"), text.rfind("}"))
    if end < start:
        raise ValueError("Malformed JSON block.")
    return json.loads(text[start : end + 1])


def _normalize_item_id(value: Any, idx: int) -> str:
    """Convierte identificadores de ítem a texto estable para unir artefactos."""
    raw = str(value or "").strip()
    if not raw:
        return f"AI_E_{idx + 1:03d}"
    if raw.isdigit():
        return f"AI_E_{int(raw):03d}"
    return raw


def _build_mock_construct_spec(construct: str) -> dict[str, Any]:
    """Genera una especificación del constructo prefabricada para el modo mock."""
    if is_big5_construct(construct):
        facetas = [
            {
                "nombre": factor_label(code),
                "descripcion": f"Dominio amplio de personalidad asociado a {factor_label(code).lower()}.",
                "conductas_observables": [f"Indicadores cotidianos de {factor_label(code).lower()}"],
                "riesgos_de_medicion": ["deseabilidad social", "sesgo cultural", "dependencia del contexto"],
            }
            for code in ["E", "N", "A", "C", "O"]
        ]
        return {
            "constructo": construct,
            "definicion_operacional": (
                "Modelo didáctico de cinco grandes dominios de personalidad: extraversión, neuroticismo, "
                "amabilidad, responsabilidad y apertura."
            ),
            "facetas": facetas,
            "advertencia": (
                "Especificación generada con fines didácticos. No sustituye revisión conceptual experta."
            ),
        }
    return {
        "constructo": construct,
        "definicion_operacional": (
            "Tendencia relativamente estable a buscar, disfrutar y sostener la interacción "
            "social con energía, iniciativa y expresión positiva en contextos cotidianos."
        ),
        "facetas": FACET_LIBRARY,
        "advertencia": (
            "Especificación generada con fines didácticos. No sustituye revisión conceptual experta."
        ),
    }


def _build_mock_items(construct_spec: dict[str, Any], n_items: int, response_format: str) -> list[dict[str, Any]]:
    """Genera un banco de ítems de respaldo en español.

    El objetivo es que el laboratorio no dependa totalmente de un modelo real
    para enseñar el flujo.
    """
    items: list[dict[str, Any]] = []
    facet_names = [facet["nombre"] for facet in construct_spec["facetas"]]
    generated = 0
    round_idx = 0
    while generated < n_items:
        for facet_index, facet in enumerate(facet_names):
            for keying in ("directa", "invertida"):
                fallback_bank_key = (
                    "Extraversión"
                    if is_big5_construct(construct_spec.get("constructo"))
                    else FACET_LIBRARY[facet_index % len(FACET_LIBRARY)]["nombre"]
                )
                bank = MOCK_ITEM_BANK.get(facet, MOCK_ITEM_BANK.get(fallback_bank_key, MOCK_ITEM_BANK["Sociabilidad"]))[keying]
                item_text = bank[round_idx % len(bank)]
                idx = generated
                if generated >= n_items:
                    break
                if round_idx >= len(bank):
                    item_text = f"{item_text.rstrip('.')} en contextos cotidianos."
                generated += 1
                items.append(
                    {
                        "item_id": f"AI_E_{idx + 1:03d}",
                        "constructo": construct_spec["constructo"],
                        "faceta": facet,
                        "item": item_text,
                        "clave": keying,
                        "formato_respuesta": response_format,
                        "justificacion": f"Item orientado a la faceta {facet.lower()} dentro de {construct_spec['constructo'].lower()}.",
                        "riesgos": ["deseabilidad social", "dependencia del contexto cultural"],
                    }
                )
            if generated >= n_items:
                break
        round_idx += 1
    return items


def _generation_trace(config: dict[str, Any], prompt_path: Path, prompt_text: str, mode: str) -> dict[str, Any]:
    """Construye la traza que acompaña a cada salida generada."""
    trace = LLMTrace(
        provider=config.get("provider", "mock_llm"),
        model_name=config.get("model_name", "mock_llm"),
        temperature=float(config.get("temperature", 0.2)),
        prompt_path=str(prompt_path),
        prompt_text=prompt_text,
        created_at=utc_now_iso(),
        mode=mode,
    )
    return trace.__dict__


def generate_construct_specification(app_config: Any) -> dict[str, Any]:
    """Genera la definición operacional y facetas del constructo."""
    root = app_config.root_dir
    prompt_path = root / "indicaciones" / "prompt_especificacion_constructo.txt"
    prompt_text = load_text(prompt_path, default="Genera una especificacion JSON del constructo.")
    llm = LLMBackend(app_config.llm)
    fallback = _build_mock_construct_spec(app_config.project["construct"])
    prompt = prompt_text.format(
        construct=app_config.project["construct"],
        language=app_config.project["language"],
        response_format=app_config.project["response_format"],
    )
    result = llm.generate_json(prompt, fallback=fallback)
    if not isinstance(result, dict):
        result = fallback
    result.setdefault("constructo", app_config.project["construct"])
    save_json(result, root / "salidas" / "items_generados" / "especificacion_constructo.json")
    save_json(
        _generation_trace(app_config.llm, prompt_path, prompt, llm.active_mode),
        root / "salidas" / "items_generados" / "traza_especificacion_constructo.json",
    )
    return result


def generate_candidate_items(app_config: Any, construct_spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Genera y limpia la lista de ítems candidatos.

    Además de generar, esta función:
    - elimina duplicados,
    - completa campos faltantes,
    - asegura el número mínimo esperado de ítems.
    """
    root = app_config.root_dir
    prompt_path = root / "indicaciones" / "prompt_generacion_items.txt"
    prompt_text = load_text(prompt_path, default="Genera una lista JSON de items.")
    llm = LLMBackend(app_config.llm)
    fallback = _build_mock_items(
        construct_spec,
        n_items=int(app_config.project["n_items_to_generate"]),
        response_format=app_config.project["response_format"],
    )
    prompt = prompt_text.format(
        construct=json.dumps(construct_spec, ensure_ascii=False, indent=2),
        n_items=app_config.project["n_items_to_generate"],
        response_format=app_config.project["response_format"],
    )
    result = llm.generate_json(prompt, fallback=fallback)
    if not isinstance(result, list):
        result = fallback

    cleaned_items: list[dict[str, Any]] = []
    seen_items: set[str] = set()
    for idx, item in enumerate(result):
        if not isinstance(item, dict):
            continue
        item_text = str(item.get("item", "")).strip()
        if not item_text:
            continue
        fingerprint = normalize_text(item_text)
        if fingerprint in seen_items:
            continue
        seen_items.add(fingerprint)
        cleaned_items.append(
            {
                "item_id": _normalize_item_id(item.get("item_id"), idx),
                "constructo": item.get("constructo") or construct_spec["constructo"],
                "faceta": item.get("faceta") or construct_spec["facetas"][idx % len(construct_spec["facetas"])]["nombre"],
                "item": item_text,
                "clave": item.get("clave", "directa"),
                "formato_respuesta": item.get("formato_respuesta", app_config.project["response_format"]),
                "justificacion": item.get("justificacion", "Sin justificación explícita."),
                "riesgos": item.get("riesgos", []),
            }
        )
    target_n = int(app_config.project["n_items_to_generate"])
    if len(cleaned_items) < target_n:
        filler = _build_mock_items(
            construct_spec,
            n_items=target_n,
            response_format=app_config.project["response_format"],
        )
        existing = {normalize_text(item["item"]) for item in cleaned_items}
        for item in filler:
            fingerprint = normalize_text(item["item"])
            if fingerprint in existing:
                continue
            cleaned_items.append(item)
            existing.add(fingerprint)
            if len(cleaned_items) >= target_n:
                break

    save_json(cleaned_items, root / "salidas" / "items_generados" / "items_generados.json")
    save_dataframe(pd.DataFrame(cleaned_items), root / "salidas" / "items_generados" / "items_generados.csv")
    save_json(
        _generation_trace(app_config.llm, prompt_path, prompt, llm.active_mode),
        root / "salidas" / "items_generados" / "traza_generacion_llm.json",
    )
    return cleaned_items

