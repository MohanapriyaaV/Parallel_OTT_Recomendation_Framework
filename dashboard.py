import streamlit as st
import pandas as pd
import json
import time
import os

st.set_page_config(page_title="Metrics Dashboard", layout="wide", initial_sidebar_state="collapsed")

st.title("Multi-Level Hybrid Parallel Recommendation Metrics")
st.markdown("### 📡 Live Telemetry Dashboard")
st.markdown("Displaying real-time optimization metrics from the **AI-Powered Recommendation Simulation**.")

log_file = "metrics_log.json"

# Apply some basic CSS to make it look premium
st.markdown("""
<style>
    div[data-testid="metric-container"] {
        background-color: #1e1e2e;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #333;
    }
</style>
""", unsafe_allow_html=True)

placeholder = st.empty()

while True:
    if os.path.exists(log_file):
        try:
            with open(log_file, 'r') as f:
                lines = f.readlines()
                
            data = [json.loads(line) for line in lines if line.strip()]
            
            if data:
                df = pd.DataFrame(data)
                
                # Keep only the most recent run for each strategy so Streamlit doesn't sum history
                df_chart = df.drop_duplicates(subset=['strategy'], keep='last')
                
                with placeholder.container():
                    
                    st.subheader("⚡ Latest Performance")
                    col1, col2, col3 = st.columns(3)
                    latest = df.iloc[-1]
                    
                    col1.metric("Training Time", f"{latest['training_time_sec']:.2f} s", delta=f"Current: {latest['strategy']}")
                    col2.metric("Inference Latency", f"{latest['inference_latency_ms']:.2f} ms", delta_color="inverse")
                    col3.metric("Memory Efficiency", f"{latest['memory_efficiency_idx']} x")
                    
                    st.markdown("---")
                    st.subheader("📊 Comparative Analysis")
                    
                    c1, c2 = st.columns(2)
                    
                    with c1:
                        st.markdown("**Model Training Time (Lower is Better)**")
                        st.bar_chart(df_chart.set_index("strategy")["training_time_sec"], color="#ff4b4b")
                        
                    with c2:
                        st.markdown("**Inference Latency (Lower is Better)**")
                        st.bar_chart(df_chart.set_index("strategy")["inference_latency_ms"], color="#45b6fe")
                        
                    st.markdown("**Memory Utilization Ratio (Higher is Better)**")
                    st.bar_chart(df_chart.set_index("strategy")["memory_efficiency_idx"], color="#00ff00")
                    
        except Exception as e:
            placeholder.error(f"Error parsing metrics: {e}")
    else:
        placeholder.info("Waiting for metric logs... Start `baselines.py` or `hybrid_executor.py`!")
        
    time.sleep(1)
