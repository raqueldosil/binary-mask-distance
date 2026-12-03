import pytest
import torch
import cv2

from affineInvariantMaskCompare import AffineInvariantMaskCompare


@pytest.fixture
def metric():
    return AffineInvariantMaskCompare()


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@pytest.fixture
def real_mask(device):
    """Load real binary mask from file"""
    mask = cv2.imread("test/fixtures/panel_18_calco.png", cv2.IMREAD_GRAYSCALE)

    # Convert to binary mask (0 and 1)
    return (mask > 0).astype("uint8")

@pytest.fixture
def synthetic_mask(device):
    """Create a non-symmetric binary mask with a nontrivial shape."""
    mask = torch.zeros(1, 1, 128, 128, device=device)

    # Ellipse
    yy, xx = torch.meshgrid(
        torch.arange(128, device=device),
        torch.arange(128, device=device),
        indexing="ij",
    )

    ellipse = (
        ((xx - 62) / 25) ** 2
        + ((yy - 60) / 16) ** 2
    ) <= 1

    # Add an asymmetric extension
    extension = (
        (xx >= 60) & (xx <= 85)
        & (yy >= 55) & (yy <= 65)
    )

    mask[0, 0] = (ellipse | extension).float()
    return mask

@pytest.mark.parametrize(
    "sample_mask",
    [
        synthetic_mask(),
        real_mask()
    ]
)
def test_moments(metric, sample_mask):
    moments = metric.moments(sample_mask)

    assert len(moments) == 2

    assert moments[0].shape == (1, 2)
    assert moments[1].shape == (1, 2, 2)

    assert torch.isfinite(moments[0]).all()
    assert torch.isfinite(moments[1]).all()


def test_moment_alignment(metric, sample_mask):
    """Check that the estimated transform aligns centroid and covariance."""
    moments = metric.moments(sample_mask)

    matrix, translation = metric.estimate_affine(
        sample_mask,
        sample_mask,
    )

    assert matrix.shape == (1, 2, 2)
    assert translation.shape == (1, 2)

    assert torch.isfinite(matrix).all()
    assert torch.isfinite(translation).all()

    # Identity-to-identity alignment should be approximately identity.
    identity = torch.eye(
        2, device=sample_mask.device
    ).unsqueeze(0)

    assert torch.allclose(matrix, identity, atol=1e-2)
    assert torch.allclose(
        translation,
        torch.zeros_like(translation),
        atol=1e-2,
    )


def test_warp_identity(metric, sample_mask):
    matrix = torch.eye(
        2, device=sample_mask.device
    ).unsqueeze(0)

    translation = torch.zeros(
        1, 2, device=sample_mask.device
    )

    warped = metric.warp(sample_mask, matrix, translation)

    assert warped.shape == sample_mask.shape
    assert torch.isfinite(warped).all()

    assert torch.allclose(
        warped,
        sample_mask,
        atol=1e-5,
    )


def test_dice_identical_masks(metric, sample_mask):
    dice = metric.dice(sample_mask, sample_mask)

    assert dice.shape == (1,)
    assert torch.allclose(
        dice,
        torch.ones_like(dice),
        atol=1e-5,
    )


def test_iou_identical_masks(metric, sample_mask):
    iou = metric.iou(sample_mask, sample_mask)

    assert iou.shape == (1,)
    assert torch.allclose(
        iou,
        torch.ones_like(iou),
        atol=1e-5,
    )


def test_dice_disjoint_masks(metric, device):
    mask_a = torch.zeros(1, 1, 32, 32, device=device)
    mask_b = torch.zeros_like(mask_a)

    mask_a[:, :, 2:10, 2:10] = 1
    mask_b[:, :, 20:28, 20:28] = 1

    dice = metric.dice(mask_a, mask_b)

    assert torch.allclose(dice, torch.zeros_like(dice))


def test_iou_disjoint_masks(metric, device):
    mask_a = torch.zeros(1, 1, 32, 32, device=device)
    mask_b = torch.zeros_like(mask_a)

    mask_a[:, :, 2:10, 2:10] = 1
    mask_b[:, :, 20:28, 20:28] = 1

    iou = metric.iou(mask_a, mask_b)

    assert torch.allclose(iou, torch.zeros_like(iou))


def test_boundary_extraction(metric, sample_mask):
    boundary = metric._boundary(sample_mask)

    assert boundary.shape == sample_mask.shape
    assert torch.isfinite(boundary).all()
    assert boundary.sum() > 0


def test_chamfer_identical_masks(metric, sample_mask):
    distance = metric.chamfer(sample_mask, sample_mask)

    assert distance.shape == (1,)
    assert torch.isfinite(distance).all()
    assert torch.allclose(
        distance,
        torch.zeros_like(distance),
        atol=1e-5,
    )


def test_compare(metric, sample_mask):
    result = metric.compare(sample_mask, sample_mask)

    assert "dice" in result
    assert "iou" in result
    assert "chamfer" in result

    assert torch.allclose(
        result["dice"],
        torch.ones_like(result["dice"]),
        atol=1e-5,
    )

    assert torch.allclose(
        result["iou"],
        torch.ones_like(result["iou"]),
        atol=1e-5,
    )

    assert torch.isfinite(result["chamfer"]).all()


def test_loss_helpers(metric, sample_mask):
    dice_loss = metric.dice_loss(sample_mask, sample_mask)
    affine_dice_loss = metric.affine_dice_loss(sample_mask, sample_mask)

    assert torch.isfinite(dice_loss)
    assert torch.isfinite(affine_dice_loss)

    assert dice_loss.item() == pytest.approx(0.0, abs=1e-5)
    assert affine_dice_loss.item() == pytest.approx(0.0, abs=1e-5)


def test_gradient_flow(metric, sample_mask):
    prediction = sample_mask.clone().requires_grad_(True)

    # Perturb the prediction so the loss is nonzero.
    prediction.data[:, :, 45:55, 75:85] = 0.3

    loss = metric.dice_loss(prediction, sample_mask)
    loss.backward()

    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_empty_mask_raises_error(metric, device):
    empty = torch.zeros(1, 1, 32, 32, device=device)

    with pytest.raises((ValueError, RuntimeError)):
        metric.moments(empty)


def test_batch_processing(metric, device):
    masks = torch.zeros(3, 1, 64, 64, device=device)

    masks[0, :, 10:30, 10:30] = 1
    masks[1, :, 20:40, 20:40] = 1
    masks[2, :, 15:45, 15:35] = 1

    moments = metric.moments(masks)

    assert moments[0].shape == (3, 2)
    assert moments[1].shape == (3, 2, 2)

    dice = metric.dice(masks, masks)
    assert dice.shape == (3,)
    assert torch.allclose(dice, torch.ones_like(dice), atol=1e-5)
