# Resumen de composición de splits

- Benchmark: `ha-gnn-e1-official`
- Dataset: `cse-cic-ids2018-improved-cns2022` `e1-flat-v1`
- Estrategia de evaluación: `e1_hybrid`
- Política de validación: `canonical_graph_window_holdout`, columna de ventana `graph_window_start`, 30 s, invariante `whole_canonical_window`
- Cobertura: todos los splits oficiales cubren las 7 clases del benchmark.

## Tamaños de splits

| Split | Filas | Clases presentes | Clases ausentes | Cobertura completa | Días |
| --- | ---: | --- | --- | --- | --- |
| train | 25164479 | 0, 1, 2, 3, 4, 5, 6 | - | sí | Friday-02-03-2018, Thursday-15-02-2018, Thursday-22-02-2018, Tuesday-20-02-2018, Wednesday-14-02-2018, Wednesday-28-02-2018 |
| val | 5641672 | 0, 1, 2, 3, 4, 5, 6 | - | sí | Friday-02-03-2018, Thursday-15-02-2018, Thursday-22-02-2018, Tuesday-20-02-2018, Wednesday-14-02-2018, Wednesday-28-02-2018 |
| test | 32388937 | 0, 1, 2, 3, 4, 5, 6 | - | sí | Friday-02-03-2018, Friday-16-02-2018, Friday-23-02-2018, Thursday-01-03-2018, Wednesday-14-02-2018, Wednesday-21-02-2018 |

## Auditoría de ventanas

- Columna de ventana: `graph_window_start`
- Definición de la clave de ventana: `(day, graph_window_start)`
- Sin solapamientos por pares: sí

| Split | Ventanas únicas | Huella de la clave de ventana |
| --- | ---: | --- |
| train | 4442 | `ae831d5b260d44e4fc6b17769ca3d6345944b276f8e820f303f0234fb7c60fa6` |
| val | 2679 | `eb1dc19aceca3108214adfdc3047f41c8bb4092b4556bf7e2a6be6cf8431151c` |
| test | 8644 | `a5345f8ac47419577e1d2df126d0e2c1ac09dc8dc75950ea2fd5c72a21d1ee30` |

| Par | Ventanas solapadas | Sin solapamiento |
| --- | ---: | --- |
| train__val | 0 | sí |
| train__test | 0 | sí |
| val__test | 0 | sí |

## Soporte por clase

| ID clase | Nombre clase | Train | Val | Test |
| ---: | --- | ---: | ---: | ---: |
| 0 | Benign | 24633268 | 5513914 | 29206247 |
| 1 | BruteForce | 141766 | 51558 | 199747 |
| 2 | DoS | 31932 | 5699 | 1803246 |
| 3 | DDoS | 244566 | 45639 | 1084194 |
| 4 | WebAttack | 176 | 32 | 230 |
| 5 | Infiltration | 41221 | 8623 | 39847 |
| 6 | Botnet | 71550 | 16207 | 55426 |
