"""
Post-processing module for LineamentLearning.

This module provides modern post-processing capabilities including clustering
and line fitting for converting probability maps to lineament predictions.
"""

import numpy as np
from typing import Tuple, List, Optional
from sklearn.cluster import DBSCAN
from sklearn.linear_model import RANSACRegressor, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

from config import InferenceConfig


class PostProcessor:
    """Post-processing for probability maps to extract lineaments.
    
    This class provides functionality to:
    1. Apply thresholding to probability maps
    2. Cluster detected regions using DBSCAN
    3. Fit lines or curves to clusters
    4. Generate final lineament predictions
    """
    
    def __init__(self, config: InferenceConfig):
        """Initialize post-processor.
        
        Args:
            config: Inference configuration with clustering parameters
        """
        self.config = config
    
    def apply_threshold(self, pmap: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Apply threshold to probability map.
        
        Args:
            pmap: Probability map (H x W)
            threshold: Probability threshold (uses config if None)
            
        Returns:
            Binary map with values above threshold
        """
        if threshold is None:
            threshold = self.config.threshold
        
        binary_map = np.zeros_like(pmap)
        binary_map[pmap >= threshold] = 1
        return binary_map
    
    def cluster_detections(self, pmap: np.ndarray, 
                          threshold: Optional[float] = None,
                          eps: Optional[float] = None,
                          min_samples: Optional[int] = None) -> np.ndarray:
        """Cluster detected regions using DBSCAN.
        
        Args:
            pmap: Probability map (H x W)
            threshold: Probability threshold (uses config if None)
            eps: DBSCAN epsilon parameter (uses config if None)
            min_samples: Minimum samples for cluster (uses config if None)
            
        Returns:
            Cluster map with cluster IDs (H x W)
        """
        # Apply threshold
        if threshold is None:
            threshold = self.config.cutoff
        binary_map = self.apply_threshold(pmap, threshold)
        
        # Get coordinates of detections
        coords = np.transpose(np.where(binary_map > 0))
        
        if len(coords) == 0:
            return np.zeros_like(pmap, dtype=np.int32)
        
        # Apply DBSCAN: use small local density threshold (works for thin 1D lineaments!)
        # and filter by total min_cluster_size after clustering.
        if eps is None:
            eps = self.config.eps
        if min_samples is None:
            min_samples = self.config.min_cluster_size

        dbscan_min_samples = max(3, min(6, int(min_samples)))
        clusterer = DBSCAN(eps=eps, min_samples=dbscan_min_samples)
        labels = clusterer.fit_predict(coords)

        # Create cluster map filtering out clusters smaller than min_samples total pixels
        cluster_map = np.zeros_like(pmap, dtype=np.int32)
        next_cid = 1
        for raw_label in sorted(set(labels.tolist())):
            if raw_label < 0:
                continue
            pts = coords[labels == raw_label]
            if len(pts) < min_samples:
                continue
            cluster_map[pts[:, 0], pts[:, 1]] = next_cid
            next_cid += 1

        return cluster_map
    
    @staticmethod
    def _pca_project(coords_rc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Rotate 2D pixel coordinates (N, 2) [row, col] into their PCA principal frame
        (u along dominant strike, v perpendicular) so fitting is 100% invariant to
        N-S, E-W, and diagonal lineament orientations.
        """
        pts = coords_rc.astype(np.float64)
        mean = pts.mean(axis=0)
        centered = pts - mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        u_axis = vt[0]
        v_axis = vt[1]
        u = centered @ u_axis
        v = centered @ v_axis
        return u, v, mean, vt

    @staticmethod
    def _pca_unproject(u: np.ndarray, v: np.ndarray, mean: np.ndarray, vt: np.ndarray) -> np.ndarray:
        return mean[None, :] + np.outer(u, vt[0]) + np.outer(v, vt[1])

    def fit_line_to_cluster(self, cluster_map: np.ndarray, 
                           cluster_id: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Fit a rotation-invariant line to a cluster via PCA principal axis + RANSAC."""
        coords = np.where(cluster_map == cluster_id)
        if len(coords[0]) < 2:
            return None

        pts = np.column_stack([coords[0], coords[1]]).astype(np.float64)
        try:
            u, v, mean, vt = self._pca_project(pts)
            if np.ptp(u) < 1e-6:
                return None
            u_col = u.reshape(-1, 1)
            if len(u) >= 4:
                ransac = RANSACRegressor(random_state=42)
                ransac.fit(u_col, v)
                u_ends = np.array([[u.min()], [u.max()]])
                v_ends = ransac.predict(u_ends)
            else:
                u_ends = np.array([[u.min()], [u.max()]])
                v_ends = np.zeros(2)
            endpoints = self._pca_unproject(u_ends.ravel(), v_ends, mean, vt)
            return endpoints[0], endpoints[1]
        except Exception:
            return None

    def fit_curve_to_cluster(self, cluster_map: np.ndarray,
                             cluster_id: int,
                             degree: int = 3) -> Optional[np.ndarray]:
        """Fit a rotation-invariant polynomial curve along the cluster's PCA principal axis."""
        coords = np.where(cluster_map == cluster_id)
        if len(coords[0]) < max(2, degree + 1):
            return None

        pts = np.column_stack([coords[0], coords[1]]).astype(np.float64)
        try:
            u, v, mean, vt = self._pca_project(pts)
            if np.ptp(u) < 1e-6:
                return None
            model = make_pipeline(PolynomialFeatures(degree), Ridge(alpha=1.0))
            model.fit(u.reshape(-1, 1), v)
            u_curve = np.linspace(u.min(), u.max(), 100)
            v_curve = model.predict(u_curve.reshape(-1, 1))
            return self._pca_unproject(u_curve, v_curve, mean, vt)
        except Exception:
            return None

    def fit_best_curve_to_cluster(self, cluster_map: np.ndarray,
                                  cluster_id: int,
                                  degrees: Optional[List[int]] = None) -> Optional[np.ndarray]:
        """
        Fit rotation-invariant polynomial curves and select degree via BIC
        (Bayesian Information Criterion) so higher degrees are only chosen when
        they genuinely improve fit beyond overfitting.
        """
        if degrees is None:
            degrees = self.config.polynomial_degrees

        coords = np.where(cluster_map == cluster_id)
        n = len(coords[0])
        if n < 2:
            return None

        pts = np.column_stack([coords[0], coords[1]]).astype(np.float64)
        try:
            u, v, mean, vt = self._pca_project(pts)
        except Exception:
            return None
        if np.ptp(u) < 1e-6:
            return None

        u_scale = max(float(np.abs(u).max()), 1.0)
        u_col = (u / u_scale).reshape(-1, 1)
        best_model = None
        best_bic = float('inf')

        for degree in degrees:
            if n <= degree + 1:
                continue
            try:
                model = make_pipeline(PolynomialFeatures(degree), Ridge(alpha=1.0))
                model.fit(u_col, v)
                v_pred = model.predict(u_col)
                mse = max(float(mean_squared_error(v, v_pred)), 1e-9)
                k = degree + 1
                bic = n * np.log(mse) + k * np.log(n)
                if bic < best_bic:
                    best_bic = bic
                    best_model = model
            except Exception:
                continue

        if best_model is None:
            return None

        u_curve = np.linspace(u.min(), u.max(), 100)
        v_curve = best_model.predict((u_curve / u_scale).reshape(-1, 1))
        return self._pca_unproject(u_curve, v_curve, mean, vt)
    
    def extract_lineaments(self, pmap: np.ndarray) -> Tuple[np.ndarray, List]:
        """Extract lineaments from probability map.
        
        Full pipeline: threshold → cluster → fit lines/curves
        
        Args:
            pmap: Probability map (H x W)
            
        Returns:
            Tuple of (cluster_map, lineaments)
            - cluster_map: Map with cluster IDs (H x W)
            - lineaments: List of fitted lines/curves, each as dict with:
                - 'cluster_id': int
                - 'type': 'line' or 'curve'
                - 'points': np.ndarray of shape (N, 2)
        """
        # Step 1: Cluster detections
        if not self.config.use_clustering:
            # No clustering - just return thresholded map
            binary_map = self.apply_threshold(pmap)
            return binary_map.astype(np.int32), []
        
        cluster_map = self.cluster_detections(pmap)
        
        # Step 2: Fit lines or curves to each cluster
        lineaments = []
        cluster_ids = np.unique(cluster_map)
        cluster_ids = cluster_ids[cluster_ids > 0]  # Exclude noise (0)
        
        for cluster_id in cluster_ids:
            # Choose fitting method based on config
            if self.config.line_fitting_method == 'Linear':
                result = self.fit_line_to_cluster(cluster_map, cluster_id)
                if result is not None:
                    start, end = result
                    points = np.array([start, end])
                    lineaments.append({
                        'cluster_id': int(cluster_id),
                        'type': 'line',
                        'points': points
                    })
            
            elif self.config.line_fitting_method == 'Curve':
                points = self.fit_curve_to_cluster(cluster_map, cluster_id, degree=3)
                if points is not None:
                    lineaments.append({
                        'cluster_id': int(cluster_id),
                        'type': 'curve',
                        'points': points
                    })
            
            elif self.config.line_fitting_method == 'BestCurve':
                points = self.fit_best_curve_to_cluster(cluster_map, cluster_id)
                if points is not None:
                    lineaments.append({
                        'cluster_id': int(cluster_id),
                        'type': 'best_curve',
                        'points': points
                    })
        
        return cluster_map, lineaments
    
    def get_cluster_statistics(self, cluster_map: np.ndarray) -> dict:
        """Get statistics about clusters.
        
        Args:
            cluster_map: Map with cluster IDs
            
        Returns:
            Dictionary with statistics
        """
        cluster_ids = np.unique(cluster_map)
        cluster_ids = cluster_ids[cluster_ids > 0]  # Exclude background/noise
        
        stats = {
            'n_clusters': len(cluster_ids),
            'cluster_sizes': [],
            'cluster_ids': cluster_ids.tolist()
        }
        
        for cluster_id in cluster_ids:
            size = np.sum(cluster_map == cluster_id)
            stats['cluster_sizes'].append(int(size))
        
        if stats['cluster_sizes']:
            stats['mean_cluster_size'] = float(np.mean(stats['cluster_sizes']))
            stats['max_cluster_size'] = int(np.max(stats['cluster_sizes']))
            stats['min_cluster_size'] = int(np.min(stats['cluster_sizes']))
        
        return stats


def process_probability_map(pmap: np.ndarray, 
                            config: InferenceConfig) -> Tuple[np.ndarray, List, dict]:
    """Convenience function to process a probability map.
    
    Args:
        pmap: Probability map (H x W)
        config: Inference configuration
        
    Returns:
        Tuple of (cluster_map, lineaments, statistics)
    """
    processor = PostProcessor(config)
    cluster_map, lineaments = processor.extract_lineaments(pmap)
    stats = processor.get_cluster_statistics(cluster_map)
    
    return cluster_map, lineaments, stats
