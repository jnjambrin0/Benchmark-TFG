# HAGNN Benchmark

Este repositorio aloja un benchmark comparativo controlado y reproducible para la clasificación multiclase de tráfico de red sobre CSE-CIC-IDS2018 improved. El propósito del trabajo no consiste en sumar una arquitectura más al panorama actual de los NIDS, sino en confrontar tres familias de modelos bajo un mismo contrato experimental:

- `MLP`, en calidad de línea base tabular fuerte.
- `GATv2`, en calidad de línea base euclídea de grafos.
- `HAGNN`, en calidad de línea base hiperbólica implementada.

El alcance se delimita deliberadamente a un único benchmark multiclase formulado sobre `label_group`, agrupado en siete clases. La métrica primaria oficial es `macro_f1` y, dada la naturaleza fuertemente desbalanceada del problema, debe interpretarse como criterio rector de toda comparación entre familias. Las métricas complementarias `weighted_f1`, `balanced_accuracy` y `accuracy` se reservan, por su parte, para caracterizar perfiles de comportamiento y matices posteriores; en ningún caso sustituyen a la métrica primaria en la lectura agregada del benchmark.


## Flujo oficial

El benchmark se materializa a través de seis etapas encadenadas. Esta secuencia no debe entenderse como un mero detalle de implementación, sino como la materialización del propio contrato experimental que permite comparar `MLP`, `GATv2` y `HAGNN` dentro del alcance real del trabajo:

```bash
python scripts/prepare_data.py --publish-evidence-dir docs/official_evidence
python scripts/build_graphs.py
python scripts/train_tabular.py --model mlp
python scripts/train_graph.py --model gatv2
python scripts/train_graph.py --model hagnn
python scripts/run_official_benchmark.py --repetitions 5 --skip-existing
python scripts/compare_results.py --repetitions 5
```

Cada etapa fija una pieza concreta del contrato, esto es, datos, grafos, entrenamiento y comparación, de modo que la validez interna del benchmark depende directamente del orden en que se ejecutan dichas etapas y de los artefactos que producen. En consecuencia, este flujo posee un peso metodológico que excede el plano meramente ejecutivo.

## Pack canónico para revisión académica

Resulta importante distinguir entre los defaults del runner y el cierre publicado, ya que ambos cumplen funciones complementarias pero no equivalentes. El runner mantiene sus defaults operativos (`BENCHMARK_SEEDS=[42, 43, 44, 45, 46]`), pero el rerun publicado para revisión académica corresponde a un cierre explícitamente curado y no a la ejecución por defecto. Concretamente, dicho cierre se llevó a cabo bajo las siguientes condiciones:

- seeds `42, 43, 44`.
- `CPU` para `MLP`.
- `CPU` para `GATv2`.
- `CPU` para `HAGNN`.

La evidencia versionada y citable de ese cierre vive en:

- `docs/official_evidence/benchmark_2026-04-10_cpu3seed/`

Esta distinción no es un asunto meramente nominal. Aunque los defaults del runner pueden seguir exponiendo cinco semillas, el pack académico publicado se corresponde estrictamente con la re-ejecución de tres semillas en CPU. Su publicación se realiza desde el root operativo de resultados del siguiente modo:

```bash
python scripts/publish_official_benchmark_evidence.py \
  --results-dir results/official_benchmark_2026-04-10_cpu3seed \
  --output-dir docs/official_evidence/benchmark_2026-04-10_cpu3seed
```

## Composición oficial de splits

`python scripts/prepare_data.py --publish-evidence-dir docs/official_evidence` publica dos capas diferenciadas, una operativa y otra versionada, las cuales cumplen funciones complementarias dentro del benchmark:

- Capa operativa en `data/processed/`:
  - `data/processed/split_composition.parquet`
  - `data/processed/split_composition_summary.json`
  - `data/processed/split_composition_summary.md`
- Capa versionada y citable en `docs/official_evidence/`:
  - `docs/official_evidence/split_composition_summary.json`
  - `docs/official_evidence/split_composition_summary.md`

La evidencia tracked en `docs/official_evidence/` no se limita a fijar el soporte por clase. Congela también la prueba temporal del split final, esto es, el número de ventanas canónicas por split, los fingerprints de `(day, graph_window_start)` y los solapes pareados esperados en `0`. Por consiguiente, la referencia para QA y manuscrito es la copia versionada en `docs/official_evidence/`, mientras que la copia en `data/processed/` se conserva como artefacto operativo regenerable.

## Auditoría estructural del grafo

`python scripts/build_graphs.py` publica igualmente dos capas de auditoría estructural. Su finalidad excede el plano estrictamente diagnóstico y consiste en dejar trazada la morfología efectiva sobre la que se entrenan y evalúan las líneas base relacionales:

- Capa operativa en `data/graphs/`:
  - `data/graphs/<split>/structure_audit.parquet`: una fila por grafo con métricas de tamaño, conectividad y contexto efectivo por `flow node`.
  - `data/graphs/structure_audit_summary.json`: resumen agregado por `train`, `val`, `test` y global.
  - `data/graphs/structure_audit_summary.md`: resumen legible para QA con tamaño, componentes, conectividad y contexto efectivo.
- Capa versionada y citable en `docs/official_evidence/`:
  - `docs/official_evidence/structure_audit_summary.json`
  - `docs/official_evidence/structure_audit_summary.md`

De este modo, el root `data/graphs/` se conserva como artefacto operativo regenerable, mientras que la copia congelada en `docs/official_evidence/` actúa como referencia estable para QA y manuscrito.

A efectos interpretativos, conviene retener tres lecturas mínimas de la auditoría:

- `all_flows_zero_peer_context` identifica grafos triviales en los que ningún `flow node` ve peers.
- `is_low_context_graph` marca grafos en los que al menos el 90% de los flows presenta `peer_context <= 1`.
- `single_component_graphs` resume cuántos grafos quedan en una sola componente conectada.

Es importante señalar que estas métricas, por sí solas, no demuestran que la señal relacional se traduzca en una mejora predictiva. Sí permiten constatar, en cambio, que la formulación host-flow-host no genera de forma sistemática grafos vacíos ni estructuras en las que casi todos los flows queden aislados. Se trata, por tanto, de una constatación de validez interna y no de una afirmación de carácter predictivo.

## Política de device y memoria

La política oficial `auto` no responde a una preferencia ergonómica, sino a una decisión metodológica motivada por el comportamiento real observado en Apple Silicon. En consecuencia:

- En Apple Silicon, la política `auto` mantiene `MLP` sin cambios en esta fase.
- En Apple Silicon, la política `auto` resuelve `GATv2` a `CPU` como ruta segura, ya que el `forward` sobre `MPS` puede hacer crecer `phys_footprint` del proceso.
- En Apple Silicon, la política `auto` resuelve `HAGNN` a `CPU` para evitar round-trips repetidos `CPU<->MPS` en las operaciones hiperbólicas.
- `--device mps` sigue disponible para `GATv2`, pero queda como ruta experimental y no segura.
- La telemetría `--mps-memory-telemetry` de `train_graph` y `--graph-mps-memory-telemetry` del runner registra `rss`, `uss`, `phys_footprint` y `phys_footprint_peak`, y añade contadores MPS cuando el device efectivo usa `MPS`.

Esta política debe interpretarse exclusivamente en el contexto del dispositivo y de la pila experimental utilizados; en ningún caso constituye una afirmación universal sobre la idoneidad de `MPS` para modelos de grafo.

## Validación canaria de memoria

Para verificar el comportamiento de memoria del runner sobre los modelos relacionales, basta con lanzar una repetición canaria con telemetría activa:

```bash
python scripts/run_official_benchmark.py --repetitions 1 --results-dir results/canary_memory --graph-mps-memory-telemetry --graph-mps-memory-telemetry-interval 10
```

Los runs de grafo publican `runtime_diagnostics` en `metadata.json` y `failure.json` con los picos de memoria real del proceso (`rss`, `uss`, `phys_footprint`) y, cuando aplica, con los picos del runtime MPS. Esta información debe interpretarse únicamente en el contexto del dispositivo y de la pila experimental utilizados, y no como una comparación universal entre arquitecturas.

## Estructura

La organización del repositorio refleja la separación entre código, artefactos generados y documentación versionada, en coherencia con la lógica del propio contrato experimental:

- `src/`: código del benchmark.
- `scripts/`: entrypoints canónicos del pipeline.
- `tests/`: suite smoke e invariantes.
- `data/processed/`, `data/graphs/` y `results/`: artefactos operativos generados; deben regenerarse en entorno limpio.
- `docs/official_evidence/`: evidencia versionada y citable del cierre empírico.

## Requisitos

- Python 3.11+
- PyTorch
- PyTorch Geometric
- pandas
- pyarrow
- scikit-learn

```bash
pip install -r requirements.txt
```

## Verificación rápida

```bash
pytest tests/ -q
```
