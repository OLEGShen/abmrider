import numpy as np
from sklearn.cluster import KMeans
import joblib
from typing import Dict, List, Tuple, Any

class CognitiveClusterer:
    def __init__(self, k_clu: int = 5, random_state: int = 42):
        self.k_clu = k_clu
        self.model = KMeans(n_clusters=k_clu, random_state=random_state)
        self.is_fitted = False
        self.cluster_centers_ = None

    def fit(self, embeddings: np.ndarray):
        """
        Fit the K-Means model on the collection of spectral embeddings.
        embeddings: (N_samples, embedding_dim)
        """
        print(f"Fitting KMeans with k={self.k_clu} on {embeddings.shape[0]} samples...")
        self.model.fit(embeddings)
        self.is_fitted = True
        self.cluster_centers_ = self.model.cluster_centers_
        return self

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted yet.")
        return self.model.predict(embeddings)

    def get_cluster_stats(self, embeddings: np.ndarray, labels: np.ndarray) -> Dict[int, Dict[str, Any]]:
        """
        Compute statistics for each cluster.
        Returns: {cluster_id: {'count': int, 'avg_spectrum': np.ndarray}}
        """
        stats = {}
        for k in range(self.k_clu):
            mask = (labels == k)
            count = np.sum(mask)
            if count > 0:
                avg_spectrum = np.mean(embeddings[mask], axis=0)
            else:
                avg_spectrum = np.zeros(embeddings.shape[1])
            
            stats[k] = {
                'count': int(count),
                'avg_spectrum': avg_spectrum.tolist()
            }
        return stats

    def save_model(self, filepath: str):
        joblib.dump(self.model, filepath)

    def load_model(self, filepath: str):
        self.model = joblib.load(filepath)
        self.is_fitted = True
        self.cluster_centers_ = self.model.cluster_centers_
        self.k_clu = self.model.n_clusters
