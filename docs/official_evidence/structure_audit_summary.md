# Auditoría estructural del benchmark de grafos oficial

- Generado el: `2026-04-10`
- Benchmark: `ha-gnn-e1-official`
- Dataset: `cse-cic-ids2018-improved-cns2022` `e1-flat-v1`
- Ventana canónica: `30s`

## Cómo es realmente el grafo actual

- Tamaño típico del grafo (ponderado por grafo): flujos p10=3.0, p50=4750.0, p90=6893.6, hosts p10=4.0, p50=1075.0, p90=1274.0, aristas serializadas p10=19.0, p50=24834.0, p90=35711.8, aristas de incidencia p10=6.0, p50=9500.0, p90=13787.2.
- Componentes y concentración (ponderado por grafo): componentes p10=1.0, p50=8.0, p90=26.0, cuota de nodos del mayor componente p10=0.9, p50=1.0, p90=1.0, cuota de flujos del mayor componente p10=0.9, p50=1.0, p90=1.0.
- Proxies de conectividad (ponderado por grafo): densidad host-flujo p10=0.0016, p50=0.0019, p90=0.5000, grado medio de flujo p10=2.0, p50=2.0, p90=2.0, grado medio de host p10=1.8, p50=8.6, p90=11.1.
- Grafos de un único componente: 3095 / 15765 (19.6%) colapsan en un único componente conexo.
- Grafos casi triviales: 910 / 15765 (5.8%) no aportan contexto a ningún nodo de flujo.
- Grafos de bajo contexto: 1427 / 15765 (9.1%) mantienen al menos el 90% de los flujos con peer_context <= 1.
- Contexto extra frente a una fila tabular (ponderado por flujo): el flujo medio ve 3243.77 flujos pares y 2.00 vecinos host; el 0.1% de los flujos no recibe contexto alguno.

## Resumen por split

| Split | Grafos | P50 flujos | P50 componentes | P50 cuota flujos comp. mayor | P50 aristas inc. | Grafos triviales | Grafos bajo contexto | Grafos un componente | Media flujos pares por flujo | Flujos sin pares |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 4442 | 5496.0 | 15.0 | 99.3% | 10992.0 | 0.0% | 0.0% | 0.2% | 1231.47 | 0.1% |
| val | 2679 | 98.0 | 3.0 | 99.4% | 196.0 | 1.3% | 3.1% | 29.5% | 986.73 | 0.1% |
| test | 8644 | 4400.0 | 6.0 | 99.6% | 8800.0 | 10.1% | 15.6% | 26.6% | 5200.37 | 0.1% |

## Preguntas respondidas

- ¿Cuántos grafos son casi triviales? 910 grafos (5.8%) no aportan contexto efectivo a ningún nodo de flujo.
- ¿Cuál es el tamaño real típico? El grafo mediano tiene 4750.0 nodos de flujo, 1075.0 nodos host y 24834.0 aristas serializadas (9500.0 aristas de incidencia).
- ¿Cómo de fragmentados están los grafos? El grafo mediano tiene 8.0 componentes conexos y el 19.6% de los grafos están totalmente conectados.
- ¿Cómo de dominante es el mayor componente? El mayor componente mediano cubre el 99.2% de los nodos y el 99.5% de los nodos de flujo.
- ¿Qué conectividad ven las capas de message passing? La densidad host-flujo mediana es 0.0019, con grados medios medianos de 2.0 para flujos y 8.6 para hosts.
- ¿Cuánto contexto extra obtiene una GNN frente a una fila tabular? De media cada flujo recibe 3243.77 flujos pares de contexto extra; el 0.1% de los flujos no recibe ninguno.
