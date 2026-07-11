# Diagrama de flujo del laboratorio

Este diagrama resume el recorrido del proyecto con un poco más de detalle, para que pueda explicarse a personas técnicas y no técnicas.

```mermaid
    flowchart LR

    A["🎯<br/><b>1. Definir el constructo</b><br/>Ejemplo: Extraversión"] --> 
    B["🤖<br/><b>2. IA generativa</b><br/>Propone definición, facetas<br/>e ítems candidatos"] --> 
    C["🧪<br/><b>3. Revisión semántica</b><br/>Embeddings y comparación<br/>con ítems IPIP"] --> 
    D["👩‍🏫<br/><b>4. Juicio experto</b><br/>Aceptar, editar, fusionar<br/>o descartar ítems"] --> 
    E["📊<br/><b>5. Evaluación psicométrica</b><br/>Consistencia, ítem-total,<br/>estructura factorial e IRT"] --> 
    F["🧠<br/><b>6. Aprendizaje automático</b><br/>Explorar versiones cortas<br/>y comparar desempeño"] --> 
    G["📝<br/><b>7. Reporte y cierre crítico</b><br/>Tablas, figuras y conclusión:<br/>plausibilidad técnica ≠ validez psicométrica"]

    classDef phase1 fill:#E8F0FE,stroke:#4A6FA5,stroke-width:2px,color:#111;
    classDef phase2 fill:#EAF7EA,stroke:#4F8A4F,stroke-width:2px,color:#111;
    classDef phase3 fill:#FFF4E5,stroke:#C77D00,stroke-width:2px,color:#111;
    classDef phase4 fill:#FCE8E6,stroke:#C04B37,stroke-width:2px,color:#111;

    class A,B phase1;
    class C,D phase2;
    class E,F phase3;
    class G phase4;
```

## Cómo leerlo

- La primera parte del flujo cubre configuración y generación asistida por IA.
- La parte central organiza la depuración semántica y la preparación de la base abierta.
- La parte final usa evidencia empírica para psicometría clásica, IRT, ML y reporte.
- Las líneas punteadas muestran respaldos automáticos o intervención humana, dos ideas centrales del laboratorio.

## Idea clave para explicarlo

La lógica del laboratorio puede resumirse así:

1. La IA propone y organiza.
2. Los datos abiertos permiten evaluar estructura y consistencia.
3. El juicio humano sigue siendo necesario para decidir qué ítems sobreviven.

Este recorrido no produce una prueba psicológica lista para uso clínico, educativo, laboral u organizacional. Es una demostración controlada para aprender qué puede apoyar la IA y qué límites siguen requiriendo validación humana y empírica.
