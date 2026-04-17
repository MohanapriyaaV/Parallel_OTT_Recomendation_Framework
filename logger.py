import json
import time
from config import LOG_FILE

def log_metric(strategy_name, training_time, inference_latency, memory_efficiency):
    """
    Logs performance metrics to a JSON line file so Streamlit can read it dynamically.
    """
    metrics = {
        "timestamp": time.time(),
        "strategy": strategy_name,
        "training_time_sec": round(training_time, 2),
        "inference_latency_ms": round(inference_latency, 2),
        "memory_efficiency_idx": round(memory_efficiency, 2)
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(metrics) + "\n")
    print(f"[{strategy_name}] logged -> Time: {metrics['training_time_sec']}s | Latency: {metrics['inference_latency_ms']}ms | Mem: {metrics['memory_efficiency_idx']}x")
