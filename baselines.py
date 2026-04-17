import numpy as np
import pandas as pd
import time
import concurrent.futures
from model import MFRecommender
from logger import log_metric
from generator import generate_data
from config import MAX_WORKERS

def run_sequential(df, model):
    start_time = time.time()
    latencies = []
    
    chunk_size = max(1, len(df) // 10)
    chunks = [df.iloc[i:i + chunk_size] for i in range(0, len(df), chunk_size)]
    for chunk in chunks:
        step_start = time.time()
        
        # 1. IO/Transfer
        model.simulate_transfer_latency()
        # 2. Compute 
        model.simulate_compute_latency(1.0)
        model.forward(chunk)
        
        step_time = time.time() - step_start
        latencies.append(step_time)
        
    total_time = time.time() - start_time
    avg_latency = np.mean(latencies) * 1000 # Convert to ms
    
    # Memory efficiency factor for sequential is base 1.0
    log_metric("Sequential", total_time, avg_latency, 1.0)

def run_data_parallel(df, model):
    start_time = time.time()
    latencies = []
    chunk_size = max(1, len(df) // 10)
    chunks = [df.iloc[i:i + chunk_size] for i in range(0, len(df), chunk_size)]
    
    # Simulate Node Sharding (Multiprocessing)
    # The dataset is partitioned, so compute time per node decreases
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        def process_shard(chunk):
            step_start = time.time()
            model.simulate_transfer_latency()
            # Compute is faster because it's sharded across nodes
            model.simulate_compute_latency(1.0 / MAX_WORKERS) 
            model.forward(chunk)
            return time.time() - step_start
            
        results = list(executor.map(process_shard, chunks))
        latencies.extend(results)

    total_time = time.time() - start_time
    # In distributed data parallel, latency is often the bottleneck due to sync (so latency doesn't drop enormously, but overall throughput does)
    avg_latency = np.mean(latencies) * 1000 
    
    # Memory efficiency improved slightly by sharding
    log_metric("Data-Level", total_time, avg_latency, 1.5)

def run_algorithm_parallel(df, model):
    start_time = time.time()
    latencies = []
    chunk_size = max(1, len(df) // 10)
    chunks = [df.iloc[i:i + chunk_size] for i in range(0, len(df), chunk_size)]
    
    # Simulate Hogwild! Threading (Algorithm parallel)
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for chunk in chunks:
            step_start = time.time()
            model.simulate_transfer_latency() # Transfer still sequential bottleneck
            
            # The compute is multi-threaded concurrently
            def compute_tile(sub_chunk):
                model.simulate_compute_latency(1.0 / MAX_WORKERS)
                model.forward(sub_chunk)
            
            sub_size = max(1, len(chunk) // MAX_WORKERS)
            sub_chunks = [chunk.iloc[i:i + sub_size] for i in range(0, len(chunk), sub_size)]
            list(executor.map(compute_tile, sub_chunks))
            
            step_time = time.time() - step_start
            latencies.append(step_time)

    total_time = time.time() - start_time
    avg_latency = np.mean(latencies) * 1000 
    
    # Memory efficiency is okay but not as good as distributed shards
    log_metric("Algorithm-Level", total_time, avg_latency, 1.3)

if __name__ == "__main__":
    df = generate_data()
    model = MFRecommender()
    print("Running Baseline 1: Sequential...")
    run_sequential(df, model)
    print("Running Baseline 2: Data-Level Parallel...")
    run_data_parallel(df, model)
    print("Running Baseline 3: Algorithm-Level Parallel...")
    run_algorithm_parallel(df, model)
    print("Baselines completed and logged.")
