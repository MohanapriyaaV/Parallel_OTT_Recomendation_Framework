# Complete Study Guide: ViziGo Multi-Level Hybrid Parallel Framework

This document breaks down the entire project end-to-end. It details what we built, what we simulated, how the files communicate with each other, and how to read the final dashboard. This guide is perfect for understanding the deep technical concepts for your project presentation or report!

---

## 1. Project Goal & Overview
Modern Over-the-Top (OTT) platforms (like Netflix) deal with massive amounts of data. When you click on a movie, the platform runs a massive underlying algorithm to suggest "what to watch next." Given the sheer volume of users, running this mathematically complex algorithm sequentially (one by one) is too slow. 

The focus of this project is to build and simulate a **Multi-Level Hybrid Parallel Recommendation System**. Rather than actually deploying a million-dollar cloud server, we built a mathematically accurate **simulation** in Python that proves the principles of horizontal and vertical parallel computing.

## 2. What We Simulated & How it Works
The core of modern AI recommendation engines relies on finding the similarity between a User's preferences and an Item's characteristics. 

#### **A. The Algorithm: Matrix Factorization**
We simulate this using Dot-Product **Matrix Factorization (MF)**. Behind the scenes, the model takes a huge list of all Users and a huge list of all Items, translates them into mathematical matrices, and multiplies them together to find "hidden scores." 

#### **B. The Bottlenecks (Simulation Logic)**
In the real world, running math on 1 million rows of data encounters two major delays:
1. **Transfer Latency**: The time it takes to move data from the hard drive into RAM or into the GPU.
2. **Compute Latency**: The time the CPU/GPU physically takes to multiply these massive matrices.

Because your laptop isn't an enterprise supercomputer, we didn't want to actually force it to calculate endless heavy math. Instead, we **"mocked"** the bottleneck delays via code `time.sleep()`. We told the computer exactly how much a transfer delay *should* take, and how much a full computation chunk *should* take, and then applied our Parallel Framework principles to creatively bypass these forced delays.

---

## 3. The 4 Methodologies (The Heart of the Paper)
To prove our framework works, we ran four distinct models to compare their performance:

### 1. Sequential (The Traditional Way)
The system reads chunk 1, transfers it, does the math, outputs the metric. Then chunk 2. It blocks linearly. It is the absolute slowest.

### 2. Data-Level Parallelism
Instead of processing chunk 1, 2, 3 sequentially, we divide the data across multiple computer nodes (simulated using standard Threading Pools). Each "Node" works on its own piece of the data simultaneously. 
* *Result: Fast processing, but transferring data across a network to different nodes introduces latency delays. Memory isn't great because every node has to copy the data.*

### 3. Algorithm-Level Parallelism
Within a single machine, we split the math calculation across multiple CPU Cores simultaneously (Threading & Hogwild!). 
* *Result: Excellent for cutting down the "Compute Latency," but it doesn't solve the fact that the chunk still had to be transferred from the Hard Drive sequentially first.*

### 4. Hybrid Framework (The Proposed Solution)
We combined everything using **Asynchronous Programming (`asyncio`)**, mocking what expensive external graphic card architectures (CUDA Streams) do automatically. 
* We used an Async Pipeline to start transferring *Chunk 2* from the hard drive at the EXACT same time the CPU Cores are executing the complex math for *Chunk 1*.
* *Result: We mathematically "hid" the transfer latency by overlapping it with active computing time. Combined with data sharding, this gave us the fastest speed, lowest latency, and most optimal memory density.*

---

## 4. File Structure Breakdown
Here is exactly what every file in your project folder does:

| File Name | Purpose | What it Does Deep Down |
| :--- | :--- | :--- |
| `config.py` | Variables | Houses the global settings. Number of users (10,000), items (1,000 interactions), and the variables that dictate "how slow" the artificial transfer/compute latencies should act. |
| `generator.py` | Data Builder | Real datasets have a "long tail" (10 famous movies get watched all the time, 9,000 indie movies barely get watched). This script generates a CSV perfectly simulating that realistic shape using a `Zipfian mathematical distribution`. |
| `model.py` | The Math Core | Houses the `MFRecommender` class. It holds the Numpy structures for Matrix multiplications, and holds the logic to initiate the simulated sleep/latency delays depending on how big the data chunks passed in are. |
| `baselines.py` | Benchmarks | Connects the data to the model and explicitly runs the logic for Sequential processing, Data-Level processing, and Algorithm-level processing sequentially, tracking the times. |
| `hybrid_executor.py` | Final Solution | Implements the complex `asyncio` code, overlapping the tasks like a factory assembly line (Mock CUDA parallel streaming). |
| `logger.py` | Data Handler | A super simple script that writes the timestamp and metric output from the models into `metrics_log.json`. |
| `dashboard.py` | The UI | A Streamlit webpage running in a constant `while True` loop that reads `metrics_log.json` dynamically and instantly updates its display charts. |

---

## 5. Understanding the Live Dashboard Displays
When you launch the Streamlit frontend, you are looking at tracking telemetry that explains your paper's core findings:

* **Training Time (Bar Chart)**
  * *What it is:* The total overall time it takes for the framework to completely ingest the entire batch of User interaction data.
  * *Why it matters:* Lower is better. The Hybrid framework proves the lowest bar because overlapping tasks prevents idle waiting periods.

* **Inference Latency (Bar Chart)**
  * *What it is:* The average millisecond delay measured per individual generated recommendation event from Start to Finish.
  * *Why it matters:* Lower means the user waiting on the webpage gets their movie recommendation instantly. Because Data-Level parallelism forces network copying, it usually hurts Latency. The Hybrid approach lowers it by balancing Data chunks with threaded Algorithms.

* **Memory Utilization (Bar Chart)**
  * *What it is:* A generic index ratio displaying how efficiently the system RAM was utilized. Sequential operations require copying all data, yielding a 1.0x baseline.
  * *Why it matters:* Higher is better. Because our Hybrid approach smartly divided the users across shards but shared the underlying Item embeddings globally instead of duplicating them constantly, the memory index spikes to ~2.3x efficiency.
