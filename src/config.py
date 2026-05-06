"""Configuración centralizada del benchmark HA-GNN."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

PATHS: dict[str, Path] = {
    "DATA_RAW": PROJECT_ROOT / "data" / "flows",
    "DATA_PROCESSED": PROJECT_ROOT / "data" / "processed",
    "DATA_GRAPHS": PROJECT_ROOT / "data" / "graphs",
    "RESULTS": PROJECT_ROOT / "results",
}

# Crear directorios si no existen
for p in PATHS.values():
    p.mkdir(parents=True, exist_ok=True)

SEED: int = 42
BENCHMARK_SEEDS: list[int] = [42, 43, 44, 45, 46]
DEVICE_STRATEGY: str = "per_model_device_policy"
DEVICE_POLICY_CHOICES: tuple[str, str, str] = ("auto", "cpu", "mps")
OFFICIAL_DEVICE_POLICY_DEFAULTS: dict[str, str] = {
    "mlp": "auto",
    "gatv2": "auto",
    # En `auto` HAGNN cae a CPU cuando hay MPS disponible para evitar los
    # rebotes CPU<->MPS de las operaciones del manifold.
    "hagnn": "auto",
}
NUM_CLASSES: int = 7  # Multiclase: 7 grupos de ataque
DATASET_ID: str = "cse-cic-ids2018-improved-cns2022"
DATASET_VERSION: str = "e1-flat-v1"
BENCHMARK_ID: str = "ha-gnn-e1-official"
BENCHMARK_SPLIT: str = "e1_hybrid"

# ── Clasificación de columnas ─────────────────────────────────────────

META_COLS: list[str] = [
    "id", "Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port",
    "Protocol", "Timestamp", "Attempted Category",
]

FEATURE_COLS: list[str] = [
    "Flow Duration",
    "Total Fwd Packet",
    "Total Bwd packets",
    "Total Length of Fwd Packet",
    "Total Length of Bwd Packet",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Fwd RST Flags",
    "Bwd RST Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Packet Length Min",
    "Packet Length Max",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWR Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Fwd Segment Size Avg",
    "Bwd Segment Size Avg",
    "Fwd Bytes/Bulk Avg",
    "Fwd Packet/Bulk Avg",
    "Fwd Bulk Rate Avg",
    "Bwd Bytes/Bulk Avg",
    "Bwd Packet/Bulk Avg",
    "Bwd Bulk Rate Avg",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "FWD Init Win Bytes",
    "Bwd Init Win Bytes",
    "Fwd Act Data Pkts",
    "Fwd Seg Size Min",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
    "ICMP Code",
    "ICMP Type",
    "Total TCP Flow Time",
]

LABEL_COL: str = "Label"

HOST_FEATURE_NAMES: list[str] = [
    "deg_total",
    "deg_src",
    "deg_dst",
    "bytes_out",
    "bytes_in",
    "pkts_out",
    "pkts_in",
    "unique_peers",
]

HOST_TRAFFIC_FEATURE_COLUMNS: dict[str, str] = {
    "fwd_bytes": "Subflow Fwd Bytes",
    "bwd_bytes": "Subflow Bwd Bytes",
    "fwd_packets": "Subflow Fwd Packets",
    "bwd_packets": "Subflow Bwd Packets",
}

GRAPH_EDGE_ATTR_NAMES: list[str] = ["src_role", "dst_role"]
GRAPH_EDGE_SEMANTICS: dict[str, list[float]] = {
    "src_host_flow": [1.0, 0.0],
    "dst_host_flow": [0.0, 1.0],
    "self_communication": [1.0, 1.0],
}
GRAPH_EDGE_ATTR_STORAGE_DTYPE: str = "uint8"
GATV2_SELF_LOOP_EDGE_ATTR: list[int] = [0, 0]

# ── Hiperparámetros de preprocesado ──────────────────────────────────
CORRELATION_THRESHOLD: float = 0.99
SKEW_THRESHOLD: float = 10.0

# ── Split temporal ────────────────────────────────────────────────────

# Todos los días del dataset en orden cronológico
ALL_DAYS: list[str] = [
    "Wednesday-14-02-2018",
    "Thursday-15-02-2018",
    "Friday-16-02-2018",
    "Tuesday-20-02-2018",
    "Wednesday-21-02-2018",
    "Thursday-22-02-2018",
    "Friday-23-02-2018",
    "Wednesday-28-02-2018",
    "Thursday-01-03-2018",
    "Friday-02-03-2018",
]

# ── Evaluación E1: Híbrido (días completos + intra-day para BruteForce/Botnet)
E1_DAY_SPLIT: dict[str, dict] = {
    "Wednesday-14-02-2018":  {"split": "train", "attack": "BruteForce", "intra_day": True},
    "Thursday-15-02-2018":   {"split": "train", "attack": "DoS"},
    "Friday-16-02-2018":     {"split": "test",  "attack": "DoS"},
    "Tuesday-20-02-2018":    {"split": "train", "attack": "DDoS"},
    "Wednesday-21-02-2018":  {"split": "test",  "attack": "DDoS"},
    "Thursday-22-02-2018":   {"split": "train", "attack": "WebAttack"},
    "Friday-23-02-2018":     {"split": "test",  "attack": "WebAttack"},
    "Wednesday-28-02-2018":  {"split": "train", "attack": "Infiltration"},
    "Thursday-01-03-2018":   {"split": "test",  "attack": "Infiltration"},
    "Friday-02-03-2018":     {"split": "train", "attack": "Botnet", "intra_day": True},
}

E1_INTRA_DAY: dict[str, dict[str, str]] = {
    # BruteForce CNS2022: 14:33–19:32, P50≈15:45
    "Wednesday-14-02-2018": {"train_end": "15:45:00", "test_start": "16:45:00"},
    # Botnet CNS2022: 14:13–19:54, P50≈16:57
    "Friday-02-03-2018":    {"train_end": "16:57:00", "test_start": "17:57:00"},
}

E1_VAL_RATIO: float = 0.15

# ── Clasificación multiclase: 7 grupos de ataque ─────────────────────

ATTACK_GROUP_NAMES: dict[int, str] = {
    0: "Benign",
    1: "BruteForce",
    2: "DoS",
    3: "DDoS",
    4: "WebAttack",
    5: "Infiltration",
    6: "Botnet",
}

# ── Defaults de entrenamiento ─────────────────────────────────────────
TRAINING_DEFAULTS: dict[str, object] = {
    "patience": 10,
    "monitor_metric": "val_macro_f1",
    "checkpoint_dir": PATHS["RESULTS"] / "trainer",
    "max_grad_norm": None,
    "fail_on_nonfinite": False,
}

TABULAR_MODEL_DEFAULTS: dict[str, object] = {
    "hidden_dim": 256,
    "num_blocks": 4,
    "dropout": 0.2,
}

TABULAR_TRAINING_DEFAULTS: dict[str, object] = {
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "patience": 12,
    "max_epochs": 100,
    "scheduler_patience": 4,
    "scheduler_factor": 0.5,
    "max_grad_norm": 1.0,
    "fail_on_nonfinite": True,
}

GATV2_MODEL_DEFAULTS: dict[str, object] = {
    # Baseline euclídeo emparejado en capacidad (~230k parámetros).
    "hidden_dim": 144,
    "heads": 2,
    "num_layers": 2,
    "concat": False,
    "classifier_hidden_dim": 72,
    "dropout": 0.15,
    "attention_dropout": 0.10,
    "normalization": "GraphNorm",
    "edge_attr_dim": len(GRAPH_EDGE_ATTR_NAMES),
}

GATV2_TRAINING_DEFAULTS: dict[str, object] = {
    "optimizer": "AdamW",
    "lr": 3e-4,
    "weight_decay": 1e-4,
}

HAGNN_MODEL_DEFAULTS: dict[str, object] = {
    # Baseline hiperbólico emparejado en capacidad (~230k parámetros).
    "hidden_dim": 288,
    "num_layers": 2,
    "classifier_hidden_dim": 128,
    "dropout": 0.2,
    "attention_dropout": 0.15,
    "edge_attr_dim": len(GRAPH_EDGE_ATTR_NAMES),
    "tangent_norm": "LayerNorm",
    "tangent_norm_eps": 1e-5,
    "tangent_max_norm": 15.0,
}

GNN_TRAINING_DEFAULTS: dict[str, object] = {
    "patience": 10,
    "monitor_metric": "val_macro_f1",
    "checkpoint_dir": PATHS["RESULTS"] / "graph_trainer",
    # Fallback solo si se usa GraphTrainer directamente; el entrypoint oficial
    # resuelve la política runtime por modelo más abajo.
    "accumulation_steps": 1,
    "max_grad_norm": 1.0,
    "fail_on_nonfinite": False,
}

TABULAR_BATCH_SIZE: int = 4096
# Fallback solo si se usa create_graph_dataloaders() directamente; el entrypoint
# oficial resuelve la política runtime por modelo.
GRAPH_BATCH_SIZE: int = 8

GRAPH_RUNTIME_DEFAULTS: dict[str, object] = {
    "batch_size_gatv2": 4,
    # En CPUs grandes, HAGNN se beneficia de un micro-batch más ancho:
    # reduce el número de batches por epoch manteniendo el batch efectivo.
    "batch_size_hagnn": 4,
    "batch_budget_metric_gatv2": "num_edges",
    "batch_budget_metric_hagnn": "num_edges",
    # El budget oficial mide coste exacto del grafo, no número de grafos. Los
    # grafos singleton grandes pueden excederlo (no son divisibles); los
    # micro-batches normales se cierran antes de cruzar el límite.
    "batch_budget_limit_gatv2": 100_000,
    "batch_budget_limit_hagnn": 100_000,
    "accumulation_steps_gatv2": 8,
    "accumulation_steps_hagnn": 8,
    "mps_memory_telemetry_enabled": False,
    "mps_memory_telemetry_interval": 100,
    "mps_per_process_memory_fraction": 0.90,
}

# ── Grafos: ventaneo temporal ─────────────────────────────────────────
WINDOW_SIZE_SECONDS: int = 30
WINDOW_STRIDE_SECONDS: int = WINDOW_SIZE_SECONDS
WINDOW_MIN_FLOWS: int = 1
WINDOW_MAX_FLOWS: int = 80_000
GRAPH_WINDOW_COLUMN: str = "graph_window_start"
GRAPH_WINDOW_ANCHOR_POLICY: str = "full_day_min_clean_timestamp"

WINDOW: dict[str, int] = {
    "size_seconds": WINDOW_SIZE_SECONDS,
    "stride_seconds": WINDOW_STRIDE_SECONDS,
    "min_flows": WINDOW_MIN_FLOWS,
    "max_flows": WINDOW_MAX_FLOWS,
}

LABEL_TO_GROUP: dict[str, int] = {
    # Benign
    "BENIGN": 0,
    # BruteForce
    "FTP-BruteForce - Attempted": 1,
    "SSH-BruteForce": 1,
    # DoS
    "DoS GoldenEye": 2,
    "DoS GoldenEye - Attempted": 2,
    "DoS Slowloris": 2,
    "DoS Slowloris - Attempted": 2,
    "DoS Hulk": 2,
    "DoS Hulk - Attempted": 2,
    # DDoS
    "DDoS-HOIC": 3,
    "DDoS-LOIC-HTTP": 3,
    "DDoS-LOIC-UDP": 3,
    "DDoS-LOIC-UDP - Attempted": 3,
    # WebAttack
    "Web Attack - Brute Force": 4,
    "Web Attack - Brute Force - Attempted": 4,
    "Web Attack - XSS": 4,
    "Web Attack - XSS - Attempted": 4,
    "Web Attack - SQL": 4,
    "Web Attack - SQL - Attempted": 4,
    # Infiltration
    "Infiltration - Communication Victim Attacker": 5,
    "Infiltration - Dropbox Download": 5,
    "Infiltration - Dropbox Download - Attempted": 5,
    "Infiltration - NMAP Portscan": 5,
    # Botnet
    "Botnet Ares": 6,
    "Botnet Ares - Attempted": 6,
}

# ── Validaciones de cobertura ────────────────────────────────────────
if len(META_COLS) + len(FEATURE_COLS) + 1 != 91:
    raise ValueError(
        "Cobertura incorrecta: "
        f"{len(META_COLS)} meta + {len(FEATURE_COLS)} feat + 1 label != 91"
    )
if set(META_COLS) & set(FEATURE_COLS):
    raise ValueError("Solapamiento entre META_COLS y FEATURE_COLS")
if LABEL_COL in META_COLS or LABEL_COL in FEATURE_COLS:
    raise ValueError("LABEL_COL no puede aparecer en META_COLS ni FEATURE_COLS")
