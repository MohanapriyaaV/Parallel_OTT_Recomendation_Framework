# config.py
import os

# Data parameters
NUM_USERS = 10000
NUM_ITEMS = 1000
NUM_INTERACTIONS = 100000 
SPARSITY_TARGET = 0.99

# Worker Parameters
MAX_WORKERS = 4 # Kept low to not freeze laptop

# Simulation Timing Constants (Mocked Latency in Seconds)
BASE_TRANSFER_LATENCY = 0.05
BASE_COMPUTE_LATENCY = 0.10

# Metrics Logging
LOG_FILE = "metrics_log.json"
