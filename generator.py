import numpy as np
import pandas as pd
import os
from config import NUM_USERS, NUM_ITEMS, NUM_INTERACTIONS

def generate_data():
    if os.path.exists("interactions.csv"):
        print("interactions.csv already exists. Skipping generation to save time.")
        return pd.read_csv("interactions.csv")
        
    print("Generating synthetic OTT interactions...")
    np.random.seed(42)
    # Zipfian distribution models the 'long tail' where few items get most views
    items = np.random.zipf(a=1.5, size=NUM_INTERACTIONS)
    # Clip to max items and 0-index
    items = np.clip(items, 1, NUM_ITEMS) - 1
    
    # Uniform users
    users = np.random.randint(0, NUM_USERS, NUM_INTERACTIONS)
    
    df = pd.DataFrame({'user_id': users, 'item_id': items})
    
    # Drop duplicates to mimic unique interactions
    df = df.drop_duplicates()
    df.to_csv("interactions.csv", index=False)
    print(f"Generated {len(df)} unique interactions.")
    print(f"Dataset Sparsity: {1.0 - (len(df) / (NUM_USERS * NUM_ITEMS)):.4f}")
    return df

if __name__ == "__main__":
    generate_data()
