# Minería de Subgrafos Frecuentes en GPU (RAPIDS) vs. CPU

Implementación y comparación de rendimiento de un algoritmo de minería
de subgrafos frecuentes (FSM, *Frequent Subgraph Mining*) de tamaño
fijo, ejecutado sobre CPU (Python/NetworkX) y sobre GPU (RAPIDS: cuDF +
CuPy). Trabajo realizado para el curso de Computación de Alto
Rendimiento (HPC), Universidad Austral de Chile.

El algoritmo sigue una estrategia de crecimiento de patrones por
niveles, inspirada en la representación de listas de embeddings de
Kessl et al. (2014). La forma canónica de un patrón se define como el
multiconjunto ordenado de etiquetas de sus nodos (ver limitaciones en
el informe).

## Estructura del repositorio

```
shared_graph.py        Generador de grafo único y determinista (NumPy),
                        usado como fuente común para CPU y GPU. Evita que
                        ambas plataformas minen grafos distintos con la
                        misma semilla.

fsm_algorithm.py        Baseline CPU (NetworkX), recorrido secuencial
                        de embeddings.

fsm_algorithm_gpu.py     Versión GPU (cuDF/CuPy): la fase de extensión se
                        expresa como join + anti-join + group-by sobre
                        tablas, vectorizado en GPU.

gpu_utils.py            Utilidades de generación/estadísticas de grafo
                        en GPU (uso histórico; reemplazado por
                        shared_graph.py en el flujo de benchmarking).
graph_loader.py          Utilidades equivalentes en CPU/pandas.

main_gpu_full.py         Script interactivo que corre el pipeline GPU
                        completo nivel por nivel y genera visualizaciones
                        (top patrones, métricas por nivel).
visualizer.py / visualizer_gpu.py   Funciones de graficado para el
                        pipeline interactivo (matplotlib).

bench.py                 Arnés de benchmarking: barre n_nodes, densidad
                        de aristas y tamaño de patrón k, corre CPU y GPU
                        sobre el mismo grafo, mide tiempo y memoria, y
                        valida que ambas implementaciones produzcan
                        resultados idénticos. Cada corrida CPU se aísla
                        en un subproceso para que un evento de memoria
                        insuficiente no interrumpa el resto del barrido.
_run_cpu_worker.py        Worker invocado por bench.py para correr cada
                        medición CPU en un proceso aislado.

plots.py                 Genera las figuras del informe a partir de los
                        CSV producidos por bench.py.

results/                 Salida de bench.py: bench_totals.csv,
                        bench_levels.csv, correctness.csv y figures/.
```

## Requisitos

**CPU (siempre necesario):**
```bash
pip install numpy pandas networkx matplotlib
```

**GPU (opcional, para la comparación completa):** requiere una GPU
NVIDIA y RAPIDS (cuDF + CuPy). Instalación recomendada vía conda/mamba
siguiendo la guía oficial: https://docs.rapids.ai/install

Sin GPU disponible, `bench.py` detecta la ausencia de cuDF
automáticamente y corre únicamente el baseline CPU.

## Uso rápido

Validar que todo corre correctamente (unos segundos, grafos chicos):
```bash
python3 bench.py --quick
```

Barrido reducido pensado para correr en ~20-30 minutos:
```bash
python3 bench.py --fast
```

Barrido final usado en el informe (solo k=2, validado CPU=GPU exacto,
timeout de CPU de 180s):
```bash
python3 bench.py --k2-final
```

Generar las figuras a partir de los resultados:
```bash
python3 plots.py
```

Los resultados quedan en `results/bench_totals.csv`,
`results/bench_levels.csv`, `results/correctness.csv` y
`results/figures/`.

## Validación de corrección

`bench.py` ejecuta al inicio una verificación que corre CPU y GPU sobre
el mismo grafo y compara, patrón por patrón, que los soportes
coincidan exactamente (`results/correctness.csv`). Para k=2 (el caso
usado en el informe) ambas implementaciones producen resultados
idénticos.

## Resultados principales

Sobre grafos sintéticos Erdős–Rényi de hasta 3200 nodos, la versión GPU
alcanza aceleraciones de hasta ~31× respecto de la CPU, con un punto de
cruce ubicado en torno a los 300–400 nodos. El detalle completo,
incluyendo metodología, entorno experimental y discusión de
limitaciones, está en el informe (no incluido en este repositorio de
código).

## Nota sobre uso de IA generativa

Parte del código de este repositorio (optimización, depuración y
diseño del arnés de benchmarking) fue desarrollado con apoyo del
asistente de inteligencia artificial generativa Claude (Anthropic),
bajo supervisión y validación directa del autor.
