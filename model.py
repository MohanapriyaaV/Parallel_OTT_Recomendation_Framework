import numpy as np
import time
from config import NUM_USERS, NUM_ITEMS, BASE_COMPUTE_LATENCY, BASE_TRANSFER_LATENCY

class MFRecommender:
    def __init__(self, latent_dim=16):
        # Initialize latent factor matrices
        self.user_embeddings = np.random.rand(NUM_USERS, latent_dim)
        self.item_embeddings = np.random.rand(NUM_ITEMS, latent_dim)

    def simulate_transfer_latency(self):
        """Simulates the Host-to-Device (CPU to GPU/Memory) transfer time bottleneck."""
        time.sleep(BASE_TRANSFER_LATENCY)
        
    def simulate_compute_latency(self, size_factor=1.0):
        """Simulates the heavy matrix multiplication compute time. Multiplying the size_factor allows distributed systems to run faster."""
        # Using max(0, val) to ensure sleep time isn't negative if optimized
        time.sleep(max(0.001, BASE_COMPUTE_LATENCY * size_factor))

    def forward(self, batch_df):
        """Standard Matrix Factorization Dot Product."""
        users = batch_df['user_id'].astype(int).tolist()
        items = batch_df['item_id'].astype(int).tolist()
        return np.sum(self.user_embeddings[users] * self.item_embeddings[items], axis=1)
