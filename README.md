# Ejemplo didactico de evaluación de isntrumentos con tecnicas ML

Laboratorio reproducible para mostrar, con fines didácticos, cómo la IA puede asistir varias fases del desarrollo de una escala breve de personalidad.

## Propósito

Este repositorio no entrega una prueba lista para uso aplicado. Su meta es documentar y ejecutar un flujo reproducible para:

- definir un constructo;
- generar ítems candidatos;
- revisarlos con LLM y embeddings;
- contrastarlos con una sección de Extraversión derivada del banco abierto Big Five;
- calcular evidencia psicométrica preliminar;
- estimar IRT cuando el entorno lo permite;
- explorar una forma corta con ML;
- producir reportes útiles para revisión psicométrica.

## Estructura

```text
ia_psicometria_demo/
├── configuraciones/
├── datos/
│   ├── crudos/
│   ├── intermedios/
│   ├── procesados/
│   └── externos/
├── documentos/
├── cuadernos/
├── indicaciones/
├── fuente/
├── guiones/
├── salidas/
│   ├── items_generados/
│   ├── revision_semantica/
│   ├── psicometria/
│   ├── forma_corta_ml/
│   ├── figuras/
│   └── reportes/
├── entorno.yml
├── requisitos.txt
├── LEEME.md
└── ejecutar_flujo.py
```

## Ejecución

### Instalación

Opción recomendada con Conda:

```powershell
conda env create -f entorno.yml
conda activate Cap_libro
```

Si no usas Conda, crea un entorno de Python 3.11 e instala:

```powershell
python -m pip install -r requisitos.txt
```

Nota: IRT requiere R y el paquete `mirt`. Si R no está disponible, el flujo sigue y deja una traza indicando que la etapa IRT fue omitida o reemplazada por un respaldo.

Corrida base:

```powershell
python ejecutar_flujo.py --config configuraciones/config_extraversion.yaml
```

Corrida en `Cap_libro`:

```powershell
.\guiones\ejecutar_flujo_cap_libro.ps1
```

Smoke sin conexión:

```powershell
.\guiones\humo_sin_conexion.ps1
```

Limpieza de artefactos regenerables:

```powershell
.\guiones\limpiar_artefactos_ejecucion.ps1
```

## Flujo general

1. `ejecutar_flujo.py` carga la configuración, prepara entorno, crea carpetas y fija semilla.
2. `fuente/generacion_items_llm.py` construye la especificación del constructo y genera los ítems.
3. `fuente/revision_items_llm.py` aplica una rúbrica inicial por ítem.
4. `fuente/cargador_openpsychometrics.py` prepara la base abierta y exporta una sección explícita de Extraversión para el laboratorio.
5. `fuente/filtro_semantico.py` calcula alineación semántica, redundancia y cola de revisión humana.
6. `fuente/psicometria_basica.py` calcula alfa, correlaciones, descriptivos y AFE.
7. `fuente/puente_irt_r.py` intenta ajustar IRT por factor y exporta `theta`.
8. `fuente/forma_corta_ml.py` compara modelos para una forma corta.
9. `fuente/constructor_reportes.py` entrega el informe narrativo y el informe de decisión psicométrica.

## Configuraciones disponibles

- [config_extraversion.yaml](</c:/JuanDa/Capitulo de libro/configuraciones/config_extraversion.yaml:1>): versión simple centrada en Extraversión.
- [config_prueba_funcional.yaml](</c:/JuanDa/Capitulo de libro/configuraciones/config_prueba_funcional.yaml:1>): corrida pequeña para pruebas funcionales.

Cada YAML define el constructo, idioma, formato de respuesta, número de ítems, semilla, modelos, datos abiertos, parámetros psicométricos, etapa ML y ruta del reporte. Cambiar la configuración es la forma esperada de repetir el laboratorio con otras condiciones.

## Advertencias de uso

- Este ejemplo tiene fines pedagógicos y no constituye una prueba psicológica validada.
- Los resultados no deben usarse para tomar decisiones clínicas, educativas, laborales u organizacionales sobre personas.
- La generación automática de ítems no equivale a evidencia de validez.
- La revisión humana experta, el pilotaje empírico y la evidencia psicométrica formal siguen siendo necesarios.

## Artefactos principales

### `salidas/items_generados/`

- `especificacion_constructo.json`: definición operativa y facetas interpretadas.
- `traza_especificacion_constructo.json`: backend, prompt y modo real usados para la definición.
- `items_generados.json` y `items_generados.csv`: banco de ítems producido por la corrida.
- `traza_generacion_llm.json`: traza completa de generación.

### `salidas/revision_semantica/`

- `revision_llm_items.csv` y `revision_llm_items.json`: primera rúbrica LLM.
- `traza_revision_llm_items.json`: traza del backend de revisión.
- `revision_embeddings_items.csv`: revisión por alineación, redundancia y cercanía a referencias abiertas.
- `cola_revision_humana.csv`: cola consolidada para aceptar, editar o descartar.
- `traza_revision_humana.json`: evidencia de cierre editorial.
- `traza_embeddings.json`: backend real de embeddings usado.

### `salidas/psicometria/`

- `metricas_clasicas.json`: resumen psicométrico principal.
- `metricas_factores.csv`: vista rápida de la subescala analizada.
- `descriptivos_items.csv`: medias y desviaciones por ítem.
- `matriz_correlaciones.csv`: correlaciones entre ítems.
- `cargas_afe.csv`: cargas de análisis factorial exploratorio.
- `advertencia_afe.json`: advertencias si el AFE cayó en respaldo.
- `parametros_irt.csv`: parámetros IRT por ítem.
- `estimaciones_theta.csv`: `theta` por participante.
- `estado_irt.json`: diagnóstico de la corrida IRT.

### `salidas/forma_corta_ml/`

- `comparacion_modelos.csv`: comparación de modelos candidatos.
- `forma_corta_seleccionada.csv`: ítems retenidos e importancia por permutación.
- `metricas_modelo.json`: resumen del mejor modelo.
- `error_por_grupo.csv`: auditoría mínima por grupo.

### `salidas/reportes/`

- `informe_demo.md`: resumen narrativo integrado de la corrida.
- `informe_decision_psicometrica.md`: artefacto corto para decisión psicométrica.

### `datos/externos/`

- `base_big5.csv`: fuente abierta completa en caché.
- `base_big5_extraversion.csv`: sección exportada solo con los ítems y variables de contexto usados por la subescala.

## Guía rápida de revisión

1. Abre `salidas/items_generados/especificacion_constructo.json`.
2. Revisa `salidas/items_generados/traza_generacion_llm.json`.
3. Revisa `salidas/revision_semantica/traza_embeddings.json`.
4. Abre `salidas/revision_semantica/cola_revision_humana.csv`.
5. Revisa `salidas/psicometria/metricas_factores.csv`.
6. Revisa `salidas/psicometria/parametros_irt.csv` y `salidas/psicometria/estimaciones_theta.csv`.
7. Cierra con `salidas/reportes/informe_demo.md` y `salidas/reportes/informe_decision_psicometrica.md`.

## Estado del entorno

- El flujo funciona dentro de `Cap_libro`.
- El runtime prepara Windows para Torch y R.
- Si `sentence-transformers` falla, el sistema intenta inferencia remota HF o respaldo `tfidf`.
- Si IRT no puede ejecutarse, la corrida no se cae: deja traza y sigue.

## Documentación

- [DISENO_IMPLEMENTACION.md](</c:/JuanDa/Capitulo de libro/documentos/DISENO_IMPLEMENTACION.md:1>)
- [DIAGRAMA_FLUJO.md](</c:/JuanDa/Capitulo de libro/documentos/DIAGRAMA_FLUJO.md:1>)
