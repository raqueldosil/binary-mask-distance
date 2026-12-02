
import torch
import torch.nn.functional as F
import numpy as np


class AffineInvariantMaskCompare:
    """
    Moment-based affine normalization and mask comparison.

    Supports:
        - Binary masks
        - Probability maps
        - Batched masks
        - Differentiable operations (except optional rotation search)

    Input convention:
        (H, W), (B, H, W), or (B, 1, H, W)

    Coordinate convention:
        x = column, y = row
    """

    def __init__(
        self,
        eps=1e-6,
        threshold=0.5,
        device=None
    ):
        self.eps = eps
        self.threshold = threshold
        self.device = device

    # --------------------------------------------------
    # Input handling
    # --------------------------------------------------

    def _prepare(self, mask):
        if not torch.is_tensor(mask):
            mask = torch.as_tensor(mask, dtype=torch.float32)

        if not mask.is_floating_point():
            mask = mask.float()

        if self.device is not None:
            mask = mask.to(self.device)

        if mask.ndim == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif mask.ndim == 3:
            mask = mask.unsqueeze(1)
        elif mask.ndim != 4:
            raise ValueError(
                "Expected (H,W), (B,H,W), or (B,1,H,W)"
            )

        if mask.shape[1] != 1:
            raise ValueError("Only single-channel masks supported.")

        return mask

    # --------------------------------------------------
    # Geometric moments
    # --------------------------------------------------

    def moments(self, mask):
        """
        Compute centroid and covariance.

        Returns:
            centroid: (B, 2)
            covariance: (B, 2, 2)
        """
        mask = self._prepare(mask)

        B, _, H, W = mask.shape

        y, x = torch.meshgrid(
            torch.arange(
                H, device=mask.device, dtype=mask.dtype
            ),
            torch.arange(
                W, device=mask.device, dtype=mask.dtype
            ),
            indexing="ij"
        )

        coords = torch.stack([x, y], dim=-1).reshape(-1, 2)

        weights = mask[:, 0].reshape(B, -1)

        mass = weights.sum(dim=1, keepdim=True)

        if torch.any(mass <= self.eps):
            raise ValueError("Empty or near-empty mask encountered.")

        centroid = (weights @ coords) / mass

        centered = coords.unsqueeze(0) - centroid.unsqueeze(1)

        covariance = torch.einsum(
            "bn,bni,bnj->bij",
            weights,
            centered,
            centered
        ) / mass.unsqueeze(-1)

        return centroid, covariance

    # --------------------------------------------------
    # Matrix square root
    # --------------------------------------------------

    def matrix_sqrt(self, matrix):
        eigenvalues, eigenvectors = torch.linalg.eigh(matrix)

        eigenvalues = eigenvalues.clamp_min(self.eps)

        return (
            eigenvectors
            @ torch.diag_embed(eigenvalues.sqrt())
            @ eigenvectors.transpose(-1, -2)
        )

    def matrix_inv_sqrt(self, matrix):
        eigenvalues, eigenvectors = torch.linalg.eigh(matrix)

        eigenvalues = eigenvalues.clamp_min(self.eps)

        return (
            eigenvectors
            @ torch.diag_embed(eigenvalues.rsqrt())
            @ eigenvectors.transpose(-1, -2)
        )

    # --------------------------------------------------
    # Affine estimation
    # --------------------------------------------------

    def estimate_affine(self, source, target):
        """
        Estimate affine transform mapping source to target.

        x_target = M @ x_source + t

        Returns:
            M: (B, 2, 2)
            t: (B, 2)
        """
        mu_s, cov_s = self.moments(source)
        mu_t, cov_t = self.moments(target)

        eye = torch.eye(
            2,
            device=cov_s.device,
            dtype=cov_s.dtype
        ).unsqueeze(0)

        cov_s = cov_s + self.eps * eye
        cov_t = cov_t + self.eps * eye

        M = (
            self.matrix_sqrt(cov_t)
            @ self.matrix_inv_sqrt(cov_s)
        )

        t = mu_t - torch.bmm(
            M, mu_s.unsqueeze(-1)
        ).squeeze(-1)

        return M, t

    # --------------------------------------------------
    # Affine warping
    # --------------------------------------------------

    def warp(self, source, M, t, output_shape=None):
        """
        Warp source into target coordinate system.

        Uses inverse mapping for grid_sample.
        """
        source = self._prepare(source)

        B, C, H, W = source.shape

        if output_shape is None:
            H_out, W_out = H, W
        else:
            H_out, W_out = output_shape

        y, x = torch.meshgrid(
            torch.arange(
                H_out, device=source.device, dtype=source.dtype
            ),
            torch.arange(
                W_out, device=source.device, dtype=source.dtype
            ),
            indexing="ij"
        )

        coords = torch.stack([x, y], dim=-1)
        coords = coords.reshape(1, H_out * W_out, 2)
        coords = coords.expand(B, -1, -1)

        # Inverse transformation:
        # x_source = M^-1 @ (x_target - t)

        M_inv = torch.linalg.inv(M)

        source_coords = torch.bmm(
            coords - t.unsqueeze(1),
            M_inv.transpose(1, 2)
        )

        grid_x = (
            2.0 * source_coords[..., 0] / max(W - 1, 1)
            - 1.0
        )

        grid_y = (
            2.0 * source_coords[..., 1] / max(H - 1, 1)
            - 1.0
        )

        grid = torch.stack([grid_x, grid_y], dim=-1)
        grid = grid.reshape(B, H_out, W_out, 2)

        return F.grid_sample(
            source,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True
        )

    # --------------------------------------------------
    # Dice and IoU
    # --------------------------------------------------

    def dice(self, mask1, mask2, soft=False):
        mask1 = self._prepare(mask1)
        mask2 = self._prepare(mask2)

        if not soft:
            mask1 = (mask1 > self.threshold).float()
            mask2 = (mask2 > self.threshold).float()

        intersection = (mask1 * mask2).sum(dim=(1, 2, 3))

        denominator = (
            mask1.sum(dim=(1, 2, 3))
            + mask2.sum(dim=(1, 2, 3))
        )

        score = (
            2 * intersection + self.eps
        ) / (
            denominator + self.eps
        )

        return score

    def iou(self, mask1, mask2):
        mask1 = (
            self._prepare(mask1) > self.threshold
        ).float()

        mask2 = (
            self._prepare(mask2) > self.threshold
        ).float()

        intersection = (mask1 * mask2).sum(dim=(1, 2, 3))

        union = (
            mask1 + mask2 - mask1 * mask2
        ).sum(dim=(1, 2, 3))

        return (intersection + self.eps) / (union + self.eps)

    # --------------------------------------------------
    # Distance transforms and contour metrics
    # --------------------------------------------------

    def _boundary(self, mask):
        """
        Approximate binary boundary using max pooling.
        """
        mask = (
            self._prepare(mask) > self.threshold
        ).float()

        eroded = 1.0 - F.max_pool2d(
            1.0 - mask,
            kernel_size=3,
            stride=1,
            padding=1
        )

        return (mask - eroded).clamp(0, 1)

    def chamfer(self, mask1, mask2):
        """
        Symmetric Chamfer distance.

        Uses torch.cdist; computational cost can be high
        for masks with many boundary pixels.
        """
        b1 = self._boundary(mask1)
        b2 = self._boundary(mask2)

        B = b1.shape[0]

        distances = []

        for i in range(B):
            p1 = torch.nonzero(b1[i, 0], as_tuple=False).float()
            p2 = torch.nonzero(b2[i, 0], as_tuple=False).float()

            if len(p1) == 0 or len(p2) == 0:
                distances.append(
                    torch.tensor(
                        float("inf"),
                        device=b1.device
                    )
                )
                continue

            d = torch.cdist(p1, p2)

            distances.append(
                d.min(dim=1).values.mean()
                + d.min(dim=0).values.mean()
            )

        return torch.stack(distances)

    # --------------------------------------------------
    # Complete affine comparison
    # --------------------------------------------------

    def compare(self, source, target, soft=False):
        """
        Normalize source to target and calculate metrics.
        """
        source = self._prepare(source)
        target = self._prepare(target)

        M, t = self.estimate_affine(source, target)

        aligned = self.warp(
            source,
            M,
            t,
            output_shape=target.shape[-2:]
        )

        return {
            "aligned_mask": aligned,
            "affine_matrix": M,
            "translation": t,
            "dice": self.dice(aligned, target, soft=soft),
            "iou": self.iou(aligned, target),
            "chamfer": self.chamfer(aligned, target)
        }

    # --------------------------------------------------
    # Loss helpers
    # --------------------------------------------------

    def dice_loss(self, source, target):
        result = self.compare(source, target, soft=True)
        return 1.0 - result["dice"].mean()

    def affine_dice_loss(self, source, target):
        return self.dice_loss(source, target)
