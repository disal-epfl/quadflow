import numpy as np
from typing import Dict, List


class Metrics:
    """
    Evaluate prediction quality of velocity fields using standard error metrics.
    Supported metrics: "rmse", "mae".
    NaN values in either prediction or ground truth are excluded from computation.
    """
    def __init__(
        self,
        near_far_field_threshold: float,
        near_above_field_threshold: float,
        min_percentage_valid_velocities: float = 0.0,
    ):
        """
        Args:
            near_far_field_threshold (float): Threshold distance to separate near and far field points.
            near_above_field_threshold (float): Threshold height to separate above and below field points.
            min_percentage_valid_velocities (float): Minimum fraction in [0, 1] of the points of a region with valid
                ground truth that must also have a valid (non-NaN) prediction. Otherwise, the metrics of that region
                and wind speed are set to NaN. 0 disables the check.
        """
        if not 0.0 <= min_percentage_valid_velocities <= 1.0:
            raise ValueError(f"min_percentage_valid_velocities must be in [0, 1], got {min_percentage_valid_velocities}.")
        self.near_far_field_threshold = near_far_field_threshold
        self.near_above_field_threshold = near_above_field_threshold
        self.min_percentage_valid_velocities = min_percentage_valid_velocities

        self.metric_fns = {
            "mse": self._mse,
            "rmse": self._rmse,
            "rmse_mag": self._rmse_mag,
            "mae": self._mae,
            "mae_mag": self._mae_mag,
            "cos_sim": self._cos_sim,
            "rel_rmse": self._rel_rmse,
        }

    def _mse(self, pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Compute Mean Squared Error over valid entries.
        Args:
            pred (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Predicted values.
            gt (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Ground truth values.
            mask (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Boolean mask of valid (non-NaN) entries.
        Returns:
            np.ndarray: [Nw] Per-wind MSE score, NaN for wind speeds with no valid entries.
        """
        mask = mask.all(axis=-1)  # [Nw, Nx*Ny*Nz]
        if mask.sum() == 0:
            return np.full(pred.shape[0], np.nan)
        
        diff = np.where(mask[..., None], pred - gt , np.nan)    # [Nw, Nx*Ny*Nz, Nc]
        per_w = np.nanmean(diff ** 2, axis=(1, 2))              # [Nw]  per-wind MSE
        return per_w                         # [Nw]


    def _rmse(self, pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Compute Root Mean Squared Error over valid entries.
        Args:
            pred (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Predicted values.
            gt (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Ground truth values.
            mask (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Boolean mask of valid (non-NaN) entries.
        Returns:
            np.ndarray: [Nw] Per-wind RMSE score, NaN for wind speeds with no valid entries.
        """
        mask = mask.all(axis=-1)  # [Nw, Nx*Ny*Nz]
        if mask.sum() == 0:
            return np.full(pred.shape[0], np.nan)
        
        diff = np.where(mask[..., None], pred - gt , np.nan)   # [Nw, Nx*Ny*Nz, Nc]
        per_w = np.sqrt(np.nanmean(diff ** 2, axis=(1, 2)))    # [Nw]  per-wind RMSE
        return per_w                        # [Nw]

    def _rmse_mag(self, pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Compute Root Mean Squared Error of velocity magnitudes over valid entries.
        Args:
            pred (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Predicted values.
            gt (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Ground truth values.
            mask (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Boolean mask of valid (non-NaN) entries.
        Returns:
            np.ndarray: [Nw] Per-wind RMSE score, NaN for wind speeds with no valid entries.
        """
        mask = mask.all(axis=-1)  # [Nw, Nx*Ny*Nz]
        if mask.sum() == 0:
            return np.full(pred.shape[0], np.nan)
        
        pred_mag = np.linalg.norm(pred, axis=-1)               # [Nw, Nx*Ny*Nz]
        gt_mag = np.linalg.norm(gt, axis=-1)                   # [Nw, Nx*Ny*Nz]
        diff = np.where(mask, pred_mag - gt_mag, np.nan)       # drop invalid points -> NaN
        per_w = np.sqrt(np.nanmean(diff ** 2, axis=1))         # [Nw]  per-wind RMSE of magnitudes
        return per_w                        # [Nw]

    def _mae(self, pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Compute Mean Absolute Error over valid entries.
        Args:
            pred (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Predicted values.
            gt (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Ground truth values.
            mask (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Boolean mask of valid (non-NaN) entries.
        Returns:
            np.ndarray: [Nw] Per-wind MAE score, NaN for wind speeds with no valid entries.
        """
        mask = mask.all(axis=-1)  # [Nw, Nx*Ny*Nz]
        if mask.sum() == 0:
            return np.full(pred.shape[0], np.nan)
        
        diff = np.where(mask[..., None], pred - gt , np.nan)   # [Nw, Nx*Ny*Nz, Nc]
        per_w = np.nanmean(np.abs(diff), axis=(1, 2))          # [Nw]  per-wind MAE
        return per_w                        # [Nw]
    
    def _mae_mag(self, pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Compute MAE of velocity magnitudes over valid entries.
        Args:
            pred (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Predicted velocity vectors (flat).
            gt (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Ground truth velocity vectors (flat).
            mask (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Boolean mask of valid (non-NaN) entries.
        Returns:
            np.ndarray: [Nw] Per-wind MAE of magnitudes, NaN for wind speeds with no valid entries.
        """
        mask = mask.all(axis=-1)  # [Nw, Nx*Ny*Nz]
        if mask.sum() == 0:
            return np.full(pred.shape[0], np.nan)
        
        pred_mag = np.linalg.norm(pred, axis=-1)               # [Nw, Nx*Ny*Nz]
        gt_mag = np.linalg.norm(gt, axis=-1)                   # [Nw, Nx*Ny*Nz]
        diff = np.where(mask, pred_mag - gt_mag, np.nan)       # drop invalid points -> NaN
        per_w = np.nanmean(np.abs(diff), axis=1)               # [Nw]  per-wind MAE of magnitudes
        return per_w                        # [Nw]
    
    def _cos_sim(self, pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Compute mean cosine similarity of velocity vectors over valid entries.
            (1/Nw) * sum_w( mean_x( (pred_wx dot gt_wx) / (||pred_wx|| * ||gt_wx||) ) )
        Zero-length vectors have no direction: the cosine similarity of a point is 0 if exactly one of the
        two vectors has zero length (e.g. a model predicting no flow), and 1 if both have zero length.
        Args:
            pred (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Predicted velocity vectors (flat).
            gt (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Ground truth velocity vectors (flat).
            mask (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Boolean mask of valid (non-NaN) entries.
        Returns:
            np.ndarray: [Nw] Per-wind Mean cosine similarity, NaN for wind speeds with no valid entries.
        """
        mask = mask.all(axis=-1)  # [Nw, Nx*Ny*Nz]
        if mask.sum() == 0:
            return np.full(pred.shape[0], np.nan)

        pred_norm = np.linalg.norm(pred, axis=-1)              # [Nw, Nx*Ny*Nz]
        gt_norm = np.linalg.norm(gt, axis=-1)                  # [Nw, Nx*Ny*Nz]
        dot = np.sum(pred * gt, axis=-1)                       # [Nw, Nx*Ny*Nz]

        # Both vectors non-zero: regular cosine similarity; exactly one zero: 0; both zero: 1.
        both_nonzero = mask & (pred_norm > 0) & (gt_norm > 0)  # [Nw, Nx*Ny*Nz]
        both_zero = mask & (pred_norm == 0) & (gt_norm == 0)   # [Nw, Nx*Ny*Nz]
        cos_sim = np.where(both_zero, 1.0, 0.0)                # [Nw, Nx*Ny*Nz]
        np.divide(dot, pred_norm * gt_norm, out=cos_sim, where=both_nonzero)  # only divide where both non-zero

        # Mean over the valid points of each wind speed, NaN for wind speeds without valid points
        n_valid = mask.sum(axis=1)                             # [Nw]
        cos_sim_sum = np.where(mask, cos_sim, 0.0).sum(axis=1) # [Nw]
        cos_sim_per_w_mean = np.divide(cos_sim_sum, n_valid, out=np.full(n_valid.shape, np.nan), where=n_valid > 0)
        return cos_sim_per_w_mean            # [Nw]
    
    def _rel_rmse(self, pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Compute Relative RMSE over valid entries: 
            (1/Nw) * sum_w( sqrt( sum_x( ||pred_wx - gt_wx||^2 ) / sum_x( ||gt_wx||^2 ) ) )
        Args:
            pred (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Predicted values.
            gt (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Ground truth values.
            mask (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Boolean mask of valid (non-NaN) entries.
        Returns:
            np.ndarray: [Nw] Per-wind Relative RMSE, NaN for wind speeds with no valid entries or zero ground truth norm.
        """
        mask = mask.all(axis=-1)  # [Nw, Nx*Ny*Nz]
        if mask.sum() == 0:
            return np.full(pred.shape[0], np.nan)

        diff = np.where(mask[..., None], pred - gt, np.nan)                                # [Nw, Nx*Ny*Nz, Nc]
        rmse_per_w = np.sqrt(np.nansum(diff ** 2, axis=(1, 2)))                             # [Nw]  per-wind RMSE numerator
        gt_masked = np.where(mask[..., None], gt, np.nan)                                   # [Nw, Nx*Ny*Nz, Nc]        
        gt_norm_per_w = np.sqrt(np.nansum(gt_masked ** 2, axis=(1, 2)))                     # [Nw]  per-wind ground truth norm
        rel_rmse_per_w = np.where(gt_norm_per_w > 0, rmse_per_w / gt_norm_per_w, np.nan)    # [Nw] per-wind relative RMSE
        return rel_rmse_per_w                                            # [Nw]


    def _region_mask(
        self,
        region: str,
        mask_flat: np.ndarray,
        xyzs: np.ndarray,
    ) -> np.ndarray:
        """
        Restrict the valid-entry mask to the given spatial region.
        Regions:
            all:   every point.
            near:  below the drone (z <= 0) within near_far_field_threshold, or
                   above the drone (z > 0) within near_above_field_threshold.
            far:   below the drone (z <= 0) beyond near_far_field_threshold.
            above: above the drone (z > 0) beyond near_above_field_threshold.
        Args:
            region (str): Region name, one of "all", "near", "far", "above".
            mask_flat (np.ndarray): [Nw, Nx*Ny*Nz, Nc] Boolean mask of valid (non-NaN) entries.
            xyzs (np.ndarray): [Nw, Nx, Ny, Nz, 3] XYZ coordinates for each velocity field point.
        Returns:
            np.ndarray: [Nw, Nx*Ny*Nz, Nc] Boolean mask of valid entries inside the region.
        """
        if region == "all":
            return mask_flat.copy()

        if xyzs is None:
            raise ValueError(f"xyzs are required to evaluate region '{region}'.")
        Nw = mask_flat.shape[0]
        below = (xyzs[..., 2] <= 0).reshape(Nw, -1, 1)              # [Nw, Nx*Ny*Nz, 1]
        dist = np.linalg.norm(xyzs, axis=-1).reshape(Nw, -1, 1)     # [Nw, Nx*Ny*Nz, 1]

        if region == "near":
            return mask_flat & (
                (below & (dist <= self.near_far_field_threshold))
                | (~below & (dist <= self.near_above_field_threshold))
            )
        if region == "far":
            return mask_flat & below & (dist > self.near_far_field_threshold)
        if region == "above":
            return mask_flat & ~below & (dist > self.near_above_field_threshold)
        raise ValueError(f"Unknown region '{region}'. Options: all, near, far, above.")

    def __call__(
        self,
        uvws_pred: np.ndarray,
        uvws_gt: np.ndarray,
        metric_list: List[str],
        region_list: List[str] = ["all"],
        xyzs: np.ndarray = None,
        components: List[int] = [0, 1, 2],
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Evaluate every requested metric in every requested region between predicted and ground truth velocity fields.
        Args:
            uvws_pred (np.ndarray): [Nw, Nx, Ny, Nz, 3] Predicted velocity field. May contain NaN.
            uvws_gt (np.ndarray): [Nw, Nx, Ny, Nz, 3] Ground truth velocity field. May contain NaN.
            metric_list (List[str]): Names of metrics to evaluate (e.g. ["rmse", "rmse_mag", "cos_sim"]).
            region_list (List[str]): Names of regions to evaluate (subset of ["all", "near", "far", "above"]).
            xyzs (np.ndarray): [Nw, Nx, Ny, Nz, 3] XYZ coordinates for each velocity field point.
                Required for every region except "all".
            components (List[int]): List of components to evaluate (0 for u, 1 for v, 2 for w).
        Returns:
            Dict[str, Dict[str, np.ndarray]]: results[metric][region] = [Nw] per-wind scores
                (NaN for wind speeds without valid entries in that region, or with a fraction of valid predictions
                below min_percentage_valid_velocities).
        """
        assert uvws_pred.shape == uvws_gt.shape, (
            f"Shape mismatch: uvws_pred {uvws_pred.shape} vs uvws_gt {uvws_gt.shape}"
        )
        assert uvws_pred.shape[-1] == 3, f"Expected last dimension of size 3 for velocity vectors, got {uvws_pred.shape[-1]}"
        uvws_pred = np.array(uvws_pred)
        uvws_gt = np.array(uvws_gt)
        Nw = uvws_pred.shape[0]

        pred_flat = uvws_pred.reshape(Nw, -1, 3)    # [Nw, Nx*Ny*Nz, 3]
        gt_flat = uvws_gt.reshape(Nw, -1, 3)        # [Nw, Nx*Ny*Nz, 3]

        pred_flat = pred_flat[..., components]      # [Nw, Nx*Ny*Nz, Nc]
        gt_flat = gt_flat[..., components]          # [Nw, Nx*Ny*Nz, Nc]

        # Mask: True where both pred and gt are valid (non-NaN)
        mask_flat = np.isfinite(pred_flat) & np.isfinite(gt_flat)  # [Nw, Nx*Ny*Nz, Nc]


        # Region masks are shared by all metrics
        region_masks = {
            region: self._region_mask(region, mask_flat, xyzs)  # [Nw, Nx*Ny*Nz, Nc]
            for region in region_list
        }

        # Fraction of the points with valid ground truth in each region that also have a valid prediction.
        # Regions (per wind speed) below min_percentage_valid_velocities are not evaluated.
        gt_mask_flat = np.isfinite(gt_flat)                         # [Nw, Nx*Ny*Nz, Nc]
        region_ok = {}
        for region, mask_region in region_masks.items():
            n_gt = self._region_mask(region, gt_mask_flat, xyzs).all(axis=-1).sum(axis=1)   # [Nw]
            n_valid = mask_region.all(axis=-1).sum(axis=1)                                # [Nw]
            frac_valid = np.divide(n_valid, n_gt, out=np.zeros(Nw), where=n_gt > 0)       # [Nw]
            region_ok[region] = frac_valid >= self.min_percentage_valid_velocities         # [Nw]

        results: Dict[str, Dict[str, np.ndarray]] = {}
        for metric in metric_list:
            results[metric] = {}
            for region, mask_region in region_masks.items():
                values = self.metric_fns[metric](pred_flat, gt_flat, mask_region)  # [Nw]
                results[metric][region] = np.where(region_ok[region], values, np.nan)  # [Nw]

        return results
