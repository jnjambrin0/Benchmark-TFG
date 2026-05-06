# Resumen del benchmark

Ganador oficial: **mlp** (`macro_f1`=0.6536 ± 0.0095).

- Benchmark: `ha-gnn-e1-official`
- Split: `e1_hybrid`
- Dataset: `cse-cic-ids2018-improved-cns2022` `e1-flat-v1`
- Huella de flujos de train: `3267fcdd481ebf5170b4dbdfb765b39a86c1902e6c5f87233c32d952ecfc4523`
- Seeds agregadas: 42, 43, 44
- Métrica primaria: `macro_f1`
- Desempate: `weighted_f1`, `balanced_accuracy`, `accuracy`
- Git commit: `73dfc908775750dc3d8cfd45c1f09e6206a306f7`

| Posición | Modelo | Macro F1 | Weighted F1 | Balanced Acc | Accuracy | Mejor seed | Peor seed | Válidas / Solicitadas |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| 1 | mlp | 0.6536 ± 0.0095 | 0.8722 ± 0.0050 | 0.6371 ± 0.0055 | 0.9107 ± 0.0022 | 44 | 43 | 3 / 3 |
| 2 | hagnn | 0.5590 ± 0.0821 | 0.9535 ± 0.0051 | 0.7520 ± 0.0100 | 0.9624 ± 0.0010 | 43 | 44 | 3 / 3 |
| 3 | gatv2 | 0.4943 ± 0.0422 | 0.9229 ± 0.0079 | 0.6422 ± 0.0373 | 0.9251 ± 0.0045 | 42 | 44 | 3 / 3 |
