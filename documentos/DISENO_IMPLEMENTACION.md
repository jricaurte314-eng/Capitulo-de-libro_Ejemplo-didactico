# Diseño de implementación vigente

## 1. Propósito

Este laboratorio demuestra un flujo reproducible de construcción instrumental asistida por IA. El alcance es didáctico, no aplicado.

El sistema debe:

- dejar trazabilidad de prompts, backend, modelo, fecha y modo real usado;
- permitir degradación controlada cuando un backend no está disponible;
- producir artefactos legibles para revisión conceptual, técnica y psicométrica;
- recordar explícitamente que plausibilidad técnica no equivale a validez psicométrica.

## 2. Estado actual del diseño

La implementación vigente está enfocada en una sola subescala: Extraversión.

El flujo operativo se ejecuta con:

```powershell
python ejecutar_flujo.py --config configuraciones/config_extraversion.yaml
```

## 3. Principios de diseño

- El pipeline debe correr de punta a punta con un solo comando.
- Las dependencias pesadas se importan después de preparar entorno.
- Toda etapa debe dejar artefactos inspeccionables.
- Las fallas de LLM, embeddings o IRT no deben derribar innecesariamente el flujo completo.
- La revisión humana sigue siendo una etapa necesaria, aunque la cola pueda cerrarse editorialmente para pruebas funcionales.

## 4. Arquitectura de carpetas

```text
ia_psicometria_demo/
├── configuraciones/
│   ├── config_extraversion.yaml
│   └── config_prueba_funcional.yaml
├── datos/
│   ├── crudos/
│   ├── intermedios/
│   ├── procesados/
│   └── externos/
├── documentos/
│   ├── DIAGRAMA_FLUJO.md
│   └── DISENO_IMPLEMENTACION.md
├── cuadernos/
│   └── 01_demo_extremo_a_extremo.ipynb
├── indicaciones/
│   ├── prompt_especificacion_constructo.txt
│   ├── prompt_generacion_items.txt
│   ├── prompt_revision_items.txt
│   └── prompt_reporte.txt
├── fuente/
│   ├── configuracion.py
│   ├── entorno_ejecucion.py
│   ├── generacion_items_llm.py
│   ├── revision_items_llm.py
│   ├── cargador_openpsychometrics.py
│   ├── filtro_semantico.py
│   ├── psicometria_basica.py
│   ├── puente_irt_r.py
│   ├── trabajador_irt_r.py
│   ├── forma_corta_ml.py
│   ├── constructor_reportes.py
│   ├── catalogo_cinco_grandes.py
│   ├── utilidades_huggingface.py
│   └── utilidades.py
├── guiones/
├── salidas/
└── ejecutar_flujo.py
```

## 5. Flujo operativo

### 5.1 Arranque

`ejecutar_flujo.py`:

- carga YAML;
- crea estructura mínima;
- prepara entorno;
- fija semillas;
- orquesta todas las etapas siguientes.

### 5.2 Preparación de entorno

`fuente/entorno_ejecucion.py`:

- carga `.env` local si existe;
- aplica mitigaciones para ML en Windows;
- intenta hacer visible R dentro de Conda;
- deja el proceso listo antes de importar librerías pesadas.

### 5.3 Generación del constructo e ítems

`fuente/generacion_items_llm.py`:

- resuelve el backend LLM;
- admite `huggingface_local` o `mock_llm`;
- genera especificación del constructo;
- genera ítems candidatos;
- guarda trazas completas de prompt y backend.

Artefactos:

- `salidas/items_generados/especificacion_constructo.json`
- `salidas/items_generados/traza_especificacion_constructo.json`
- `salidas/items_generados/items_generados.json`
- `salidas/items_generados/items_generados.csv`
- `salidas/items_generados/traza_generacion_llm.json`

### 5.4 Revisión LLM de ítems

`fuente/revision_items_llm.py`:

- aplica una rúbrica estructurada por ítem;
- calcula claridad, alineación, sesgo, deseabilidad social y necesidad de revisión humana;
- exporta salidas legibles para revisión posterior.

Artefactos:

- `salidas/revision_semantica/revision_llm_items.json`
- `salidas/revision_semantica/revision_llm_items.csv`
- `salidas/revision_semantica/traza_revision_llm_items.json`

### 5.5 Base abierta Big Five

`fuente/cargador_openpsychometrics.py`:

- usa caché local si existe;
- descarga `big5.zip` si hace falta;
- extrae la base y el código;
- exporta una sección visible de Extraversión para evitar mezclar el laboratorio con el resto de factores;
- limpia respuestas Likert;
- invierte ítems reversos;
- toma muestra reproducible;
- genera respaldo sintético si no puede usar datos abiertos.

Artefactos:

- `datos/crudos/big5.zip`
- `datos/externos/base_big5.csv`
- `datos/externos/base_big5_extraversion.csv`
- `datos/externos/codigo_big5.txt`
- `datos/procesados/muestra_big5_extraversion.csv`
- `datos/procesados/metadatos_muestra_big5.json`

### 5.6 Filtro semántico

`fuente/filtro_semantico.py`:

- calcula embeddings de ítems, facetas y definición del constructo;
- mide alineación ítem-constructo;
- detecta redundancia ítem-ítem;
- compara contra referencias abiertas;
- consolida la cola de revisión humana.

La etapa soporta:

- embeddings locales;
- inferencia remota con HF;
- respaldo `tfidf` para modo sin conexión.

Artefactos:

- `salidas/revision_semantica/revision_embeddings_items.csv`
- `salidas/revision_semantica/cola_revision_humana.csv`
- `salidas/revision_semantica/traza_revision_humana.json`
- `salidas/revision_semantica/traza_embeddings.json`
- `salidas/figuras/mapa_calor_redundancia_items.png`

### 5.7 Psicometría básica

`fuente/psicometria_basica.py`:

- calcula alfa de Cronbach;
- calcula correlaciones ítem-total corregidas;
- construye descriptivos por ítem;
- construye matriz de correlaciones;
- ejecuta AFE de un factor por grupo;
- deja advertencia si cae en respaldo.

Artefactos:

- `salidas/psicometria/metricas_clasicas.json`
- `salidas/psicometria/metricas_factores.csv`
- `salidas/psicometria/descriptivos_items.csv`
- `salidas/psicometria/matriz_correlaciones.csv`
- `salidas/psicometria/cargas_afe.csv`
- `salidas/psicometria/advertencia_afe.json`
- `salidas/figuras/cargas_afe.png`

### 5.8 IRT opcional

`fuente/puente_irt_r.py` y `fuente/trabajador_irt_r.py`:

- verifican entorno R;
- ejecutan un trabajador por factor;
- generan parámetros IRT y estimaciones `theta`;
- si el entorno no está listo, dejan estado claro y siguen.

Artefactos:

- `salidas/psicometria/parametros_irt.csv`
- `salidas/psicometria/estimaciones_theta.csv`
- `salidas/psicometria/estado_irt.json`
- `datos/intermedios/entrada_irt_*.csv`
- `datos/intermedios/trabajador_irt_*/`

### 5.9 Forma corta con ML

`fuente/forma_corta_ml.py`:

- usa `sum_score` o `theta` como objetivo;
- selecciona ítems candidatos;
- entrena `ElasticNet` y `RandomForestRegressor`;
- compara desempeño;
- calcula importancia por permutación;
- audita error por grupo.

Artefactos:

- `salidas/forma_corta_ml/comparacion_modelos.csv`
- `salidas/forma_corta_ml/forma_corta_seleccionada.csv`
- `salidas/forma_corta_ml/metricas_modelo.json`
- `salidas/forma_corta_ml/error_por_grupo.csv`
- `salidas/figuras/predicho_vs_observado_ml.png`
- `salidas/figuras/error_por_grupo.png`

### 5.10 Reportes

`fuente/constructor_reportes.py`:

- consolida artefactos previos;
- redacta el informe narrativo;
- redacta el informe de decisión psicométrica;
- deja una vista final para entrega o revisión.

Artefactos:

- `salidas/reportes/informe_demo.md`
- `salidas/reportes/informe_decision_psicometrica.md`

## 6. Configuraciones vigentes

### `config_extraversion.yaml`

Escenario simple para correr el laboratorio con un solo factor.

### `config_prueba_funcional.yaml`

Escenario pequeño para smoke tests o validaciones técnicas rápidas.

## 7. Estrategia de robustez

- Si el backend principal no responde, el sistema cae al respaldo configurado.
- Si los embeddings locales no están disponibles, intenta remoto u offline `tfidf`.
- Si no hay datos abiertos accesibles, genera muestra sintética.
- Si R o `rpy2` fallan, IRT queda omitido con traza.
- Si alguna figura falla, el flujo debe seguir siempre que la salida sustantiva esté disponible.

## 8. Cierre y live-test

Antes de una prueba en vivo:

1. ejecutar `.\guiones\limpiar_artefactos_ejecucion.ps1`;
2. confirmar variables de entorno reales para Hugging Face si se usará inferencia remota;
3. correr la configuración correspondiente;
4. revisar primero las trazas de generación y embeddings;
5. cerrar con los dos reportes de `salidas/reportes/`.

## 9. Advertencias obligatorias

- Este ejemplo tiene fines pedagógicos y no constituye una prueba psicológica validada.
- Los resultados no deben usarse para tomar decisiones clínicas, educativas, laborales u organizacionales sobre personas.
- Este flujo no valida una prueba psicológica.
- Generación automática no equivale a validez de contenido.
- Similitud semántica no equivale a evidencia estructural.
- Predicción no equivale a medición.
- Una forma corta con buen ajuste predictivo no equivale a equivalencia psicométrica.
