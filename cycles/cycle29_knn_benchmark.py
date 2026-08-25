"""
cycle29_knn_benchmark.py  --  Cycle 29: Nearest-Neighbor Retrieval Latency Benchmark

Benchmarks 4 nearest-neighbor search algorithms at varying scales (1K, 10K, 50K, 100K)
for two dimensions: D=32 (micro-model) and D=768 (125M model).

Metrics collected:
1. Lookup Latency (ms per 100 queries)
2. Index Memory Size (MB)
3. Recall Accuracy (Top-16 Jaccard similarity vs. Exact GEMM)
"""

import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Popcount Bit-Hack for Vectorized Hamming Distance
# ---------------------------------------------------------------------------
def popcount64(x):
    """
    Vectorized 64-bit population count (bit-hack) in NumPy.
    Computes the number of set bits (1s) for an array of uint64 values.
    """
    x = x.astype(np.uint64)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0f0f0f0f0f0f0f0f)
    x = x + (x >> np.uint64(8))
    x = x + (x >> np.uint64(16))
    x = x + (x >> np.uint64(32))
    return (x & np.uint64(0x7f)).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Exact GEMM Search (Floating-Point Baseline)
# ---------------------------------------------------------------------------
class GEMMSearch:
    def __init__(self, K):
        self.K = K.astype(np.float32)
        self.K_sq = np.sum(self.K**2, axis=1, keepdims=True).T

    def search(self, Q, k=16):
        Q_sq = np.sum(Q**2, axis=1, keepdims=True)
        # L2 Distance expansion: Q_sq + K_sq - 2 * (Q @ K.T)
        dists = np.sqrt(np.maximum(0.0, Q_sq + self.K_sq - 2.0 * np.dot(Q, self.K.T)))
        return np.argsort(dists, axis=1)[:, :k]

    def get_memory_mb(self):
        # Float32 matrix size
        return self.K.nbytes / (1024 * 1024)


# ---------------------------------------------------------------------------
# 2. Locality Sensitive Hashing (LSH Popcount Search)
# ---------------------------------------------------------------------------
class LSHPopcountSearch:
    def __init__(self, K, num_bits=64, seed=42):
        self.num_bits = num_bits
        N, D = K.shape
        rng = np.random.RandomState(seed)
        
        # Random projection matrix
        self.W_p = rng.randn(num_bits, D).astype(np.float32)
        
        # Project database to binary code (N, 64)
        Proj = np.dot(K, self.W_p.T) >= 0.0
        
        # Pack bits into uint64
        self.packed = np.zeros(N, dtype=np.uint64)
        for col in range(num_bits):
            self.packed |= (Proj[:, col].astype(np.uint64) << np.uint64(col))

    def search(self, Q, k=16):
        M = Q.shape[0]
        # Project queries
        Proj_Q = np.dot(Q, self.W_p.T) >= 0.0
        packed_Q = np.zeros(M, dtype=np.uint64)
        for col in range(self.num_bits):
            packed_Q |= (Proj_Q[:, col].astype(np.uint64) << np.uint64(col))
            
        results = np.zeros((M, k), dtype=np.int32)
        # Compute Hamming distance for each query
        for i in range(M):
            hamming_dists = popcount64(packed_Q[i] ^ self.packed)
            results[i] = np.argsort(hamming_dists)[:k]
        return results

    def get_memory_mb(self):
        # 64-bit array + projection matrix
        return (self.packed.nbytes + self.W_p.nbytes) / (1024 * 1024)


# ---------------------------------------------------------------------------
# 3. Voronoi Centroid Routing (K-Means Search)
# ---------------------------------------------------------------------------
class VoronoiSearch:
    def __init__(self, K, num_clusters=None, max_iters=8, seed=42):
        self.K = K.astype(np.float32)
        N, D = K.shape
        if num_clusters is None:
            num_clusters = int(np.sqrt(N))
        self.num_clusters = max(2, num_clusters)
        
        # Simple fast K-Means
        rng = np.random.RandomState(seed)
        self.centroids = self.K[rng.choice(N, self.num_clusters, replace=False)].copy()
        
        # Run K-Means
        for _ in range(max_iters):
            c_sq = np.sum(self.centroids**2, axis=1, keepdims=True).T
            d_sq = np.sum(self.K**2, axis=1, keepdims=True)
            dists = d_sq + c_sq - 2.0 * np.dot(self.K, self.centroids.T)
            labels = np.argmin(dists, axis=1)
            
            # Update centroids
            for c in range(self.num_clusters):
                mask = (labels == c)
                if np.any(mask):
                    self.centroids[c] = np.mean(self.K[mask], axis=0)
                    
        # Re-assign labels
        c_sq = np.sum(self.centroids**2, axis=1, keepdims=True).T
        d_sq = np.sum(self.K**2, axis=1, keepdims=True)
        dists = d_sq + c_sq - 2.0 * np.dot(self.K, self.centroids.T)
        self.labels = np.argmin(dists, axis=1)
        
        # Group indices
        self.bucket_indices = {c: [] for c in range(self.num_clusters)}
        for idx, label in enumerate(self.labels):
            self.bucket_indices[label].append(idx)
        for c in range(self.num_clusters):
            self.bucket_indices[c] = np.array(self.bucket_indices[c], dtype=np.int32)

    def search(self, Q, k=16, n_centroids_to_search=3):
        M = Q.shape[0]
        results = np.zeros((M, k), dtype=np.int32)
        
        # Distances between queries and centroids
        c_sq = np.sum(self.centroids**2, axis=1, keepdims=True).T
        q_sq = np.sum(Q**2, axis=1, keepdims=True)
        c_dists = q_sq + c_sq - 2.0 * np.dot(Q, self.centroids.T)
        
        for i in range(M):
            nearest_centroids = np.argsort(c_dists[i])[:n_centroids_to_search]
            
            # Combine bucket indices
            candidates = []
            for c in nearest_centroids:
                candidates.extend(self.bucket_indices[c])
            candidates = np.array(candidates, dtype=np.int32)
            
            if len(candidates) < k:
                # Fallback to full database search if not enough candidates
                d = np.sum((self.K - Q[i])**2, axis=1)
                results[i] = np.argsort(d)[:k]
            else:
                # Compute exact distances to candidate subset
                cand_vectors = self.K[candidates]
                d = np.sum((cand_vectors - Q[i])**2, axis=1)
                local_top_k = np.argsort(d)[:k]
                results[i] = candidates[local_top_k]
                
        return results

    def get_memory_mb(self):
        # Database size + centroids size + bucket indices array overhead
        indices_bytes = sum(arr.nbytes for arr in self.bucket_indices.values())
        return (self.K.nbytes + self.centroids.nbytes + indices_bytes) / (1024 * 1024)


# ---------------------------------------------------------------------------
# 4. PCA Squeezer Search (Dimensionality Reduction + Re-ranking)
# ---------------------------------------------------------------------------
class PCASearch:
    def __init__(self, K, d_dim=None):
        self.K = K.astype(np.float32)
        N, D = K.shape
        if d_dim is None:
            d_dim = min(16, D // 2) if D > 8 else 4
        self.d_dim = max(2, d_dim)
        
        # Center database
        self.mean = np.mean(self.K, axis=0)
        K_centered = self.K - self.mean
        
        # SVD on covariance matrix
        cov = np.dot(K_centered.T, K_centered) / N
        U, S, Vt = np.linalg.svd(cov)
        
        self.P_matrix = U[:, :self.d_dim]  # (D, d) projection matrix
        self.K_projected = np.dot(K_centered, self.P_matrix)  # (N, d)
        self.K_proj_sq = np.sum(self.K_projected**2, axis=1, keepdims=True).T

    def search(self, Q, k=16, filter_scale=10):
        M = Q.shape[0]
        results = np.zeros((M, k), dtype=np.int32)
        
        # Center and project queries
        Q_centered = Q - self.mean
        Q_projected = np.dot(Q_centered, self.P_matrix)
        
        # Distance math in projected space (d dimensions)
        q_proj_sq = np.sum(Q_projected**2, axis=1, keepdims=True)
        d_proj = np.sqrt(np.maximum(0.0, q_proj_sq + self.K_proj_sq - 2.0 * np.dot(Q_projected, self.K_projected.T)))
        
        # Find candidate indexes to re-rank
        num_candidates = max(200, filter_scale * k)
        candidate_matrix = np.argsort(d_proj, axis=1)[:, :num_candidates]
        
        # Re-rank in high-dimensional space
        for i in range(M):
            candidates = candidate_matrix[i]
            cand_vectors = self.K[candidates]
            d = np.sum((cand_vectors - Q[i])**2, axis=1)
            local_top_k = np.argsort(d)[:k]
            results[i] = candidates[local_top_k]
            
        return results

    def get_memory_mb(self):
        # Database size + projected database size + projection matrix
        return (self.K.nbytes + self.K_projected.nbytes + self.P_matrix.nbytes) / (1024 * 1024)


# ---------------------------------------------------------------------------
# Jaccard Recall Overlap Metric
# ---------------------------------------------------------------------------
def compute_jaccard_recall(exact_results, approx_results):
    """
    Computes Jaccard overlap: |Exact_set AND Approx_set| / |Exact_set|
    Averaged over all queries.
    """
    total_recall = 0.0
    M = exact_results.shape[0]
    for i in range(M):
        e_set = set(exact_results[i])
        a_set = set(approx_results[i])
        overlap = len(e_set.intersection(a_set))
        total_recall += overlap / len(e_set)
    return total_recall / M


# ---------------------------------------------------------------------------
# Benchmarking Execution Sweep
# ---------------------------------------------------------------------------
def run_benchmark(dimension, scales, num_queries=100, k=16):
    print(f"\n[BENCHMARK] Running dimension D={dimension} with {num_queries} queries...")
    
    results = {
        "Exact GEMM": {"time": [], "memory": [], "recall": []},
        "LSH Popcount": {"time": [], "memory": [], "recall": []},
        "Voronoi Centroid": {"time": [], "memory": [], "recall": []},
        "PCA Re-ranking": {"time": [], "memory": [], "recall": []}
    }
    
    rng = np.random.RandomState(42)
    # Generate 100 queries
    Q = rng.randn(num_queries, dimension).astype(np.float32)
    
    for scale in scales:
        print(f"  - Database scale N={scale}...")
        # Generate database keys
        K = rng.randn(scale, dimension).astype(np.float32)
        
        # 1. Exact GEMM
        engine_gemm = GEMMSearch(K)
        t0 = time.perf_counter()
        exact_res = engine_gemm.search(Q, k=k)
        t_gemm = (time.perf_counter() - t0) * 1000.0  # ms
        
        results["Exact GEMM"]["time"].append(t_gemm)
        results["Exact GEMM"]["memory"].append(engine_gemm.get_memory_mb())
        results["Exact GEMM"]["recall"].append(1.0)
        
        # 2. LSH Popcount
        engine_lsh = LSHPopcountSearch(K, num_bits=64)
        t0 = time.perf_counter()
        lsh_res = engine_lsh.search(Q, k=k)
        t_lsh = (time.perf_counter() - t0) * 1000.0
        
        results["LSH Popcount"]["time"].append(t_lsh)
        results["LSH Popcount"]["memory"].append(engine_lsh.get_memory_mb())
        results["LSH Popcount"]["recall"].append(compute_jaccard_recall(exact_res, lsh_res))
        
        # 3. Voronoi Centroid
        engine_voronoi = VoronoiSearch(K)
        t0 = time.perf_counter()
        voronoi_res = engine_voronoi.search(Q, k=k, n_centroids_to_search=3)
        t_vor = (time.perf_counter() - t0) * 1000.0
        
        results["Voronoi Centroid"]["time"].append(t_vor)
        results["Voronoi Centroid"]["memory"].append(engine_voronoi.get_memory_mb())
        results["Voronoi Centroid"]["recall"].append(compute_jaccard_recall(exact_res, voronoi_res))
        
        # 4. PCA Re-ranking
        engine_pca = PCASearch(K)
        t0 = time.perf_counter()
        pca_res = engine_pca.search(Q, k=k, filter_scale=10)
        t_pca = (time.perf_counter() - t0) * 1000.0
        
        results["PCA Re-ranking"]["time"].append(t_pca)
        results["PCA Re-ranking"]["memory"].append(engine_pca.get_memory_mb())
        results["PCA Re-ranking"]["recall"].append(compute_jaccard_recall(exact_res, pca_res))
        
    return results


def main():
    scales = [1000, 10000, 50000, 100000]
    
    # Run D=32
    res_32 = run_benchmark(dimension=32, scales=scales)
    # Run D=768
    res_768 = run_benchmark(dimension=768, scales=scales)
    
    # ---------------------------------------------------------------------------
    # Output Results Table
    # ---------------------------------------------------------------------------
    methods = ["Exact GEMM", "LSH Popcount", "Voronoi Centroid", "PCA Re-ranking"]
    for d_val, res_data in [(32, res_32), (768, res_768)]:
        print("\n" + "=" * 80)
        print(f"   BENCHMARK SUMMARY (D={d_val}) | 100 Queries")
        print("=" * 80)
        print(f"{'Method':<20} | {'Scale 1K (ms/MB)':<18} | {'Scale 10K':<12} | {'Scale 50K':<12} | {'Scale 100K (Recall)':<18}")
        print("-" * 80)
        for m in methods:
            t_1k, m_1k = res_data[m]["time"][0], res_data[m]["memory"][0]
            t_10k, m_10k = res_data[m]["time"][1], res_data[m]["memory"][1]
            t_50k, m_50k = res_data[m]["time"][2], res_data[m]["memory"][2]
            t_100k, m_100k = res_data[m]["time"][3], res_data[m]["memory"][3]
            rec_100k = res_data[m]["recall"][3]
            
            print(f"{m:<20} | {t_1k:5.1f}ms / {m_1k:4.2f}MB | {t_10k:5.1f}ms     | {t_50k:5.1f}ms     | {t_100k:5.1f}ms ({rec_100k * 100.0:5.1f}%)")
        print("=" * 80)
        
    # ---------------------------------------------------------------------------
    # Plotting Curves
    # ---------------------------------------------------------------------------
    print("\nGenerating comparison plots...")
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor('#1a1a1e')
    
    colors = {
        "Exact GEMM": "#42a5f5",      # Blue
        "LSH Popcount": "#ef5350",    # Red
        "Voronoi Centroid": "#ffa726",# Orange
        "PCA Re-ranking": "#26a69a"   # Teal
    }
    
    # Plot Layout:
    # Row 0: D=32 (Left: Latency vs. Scale, Right: Recall vs. Scale)
    # Row 1: D=768 (Left: Latency vs. Scale, Right: Recall vs. Scale)
    
    for row_idx, (d_val, res_data) in enumerate([(32, res_32), (768, res_768)]):
        ax_lat = axs[row_idx, 0]
        ax_rec = axs[row_idx, 1]
        
        # Style axes
        for ax in [ax_lat, ax_rec]:
            ax.set_facecolor('#232329')
            ax.tick_params(colors='#a1a1a8')
            ax.xaxis.label.set_color('#e3e3e6')
            ax.yaxis.label.set_color('#e3e3e6')
            ax.title.set_color('#e3e3e6')
            ax.grid(color='#3c3c43', linestyle=':', alpha=0.5)
            
        # 1. Latency plot
        for m in methods:
            ax_lat.plot(scales, res_data[m]["time"], color=colors[m], marker='o', linewidth=2.0, label=m)
        ax_lat.set_xscale('log')
        ax_lat.set_xlabel("Database Scale (N)")
        ax_lat.set_ylabel("Latency (ms per 100 queries)")
        ax_lat.set_title(f"Retrieval Latency vs Scale (D={d_val})")
        if row_idx == 0:
            ax_lat.legend(facecolor='#2d2d34', edgecolor='none', loc='upper left')
            
        # 2. Recall plot
        for m in methods:
            ax_rec.plot(scales, res_data[m]["recall"], color=colors[m], marker='s', linewidth=2.0, label=m)
        ax_rec.set_xscale('log')
        ax_rec.set_xlabel("Database Scale (N)")
        ax_rec.set_ylabel("Recall Accuracy (Jaccard)")
        ax_rec.set_ylim(0.0, 1.05)
        ax_rec.set_title(f"Retrieval Recall vs Scale (D={d_val})")
        
    plt.tight_layout()
    
    # Save chart
    plot_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "cycle29_knn_benchmark.png")
    plt.savefig(plot_path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    
    print(f"Benchmark completed successfully! Plot saved to: {plot_path}")


if __name__ == "__main__":
    main()
