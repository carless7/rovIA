import numpy as np
import pytest
import torch

from rovia.data import augment, resize
from rovia.files import parse_msl
from rovia.metrics import Reliability, confusion, scores
from rovia.models import CHANNELS, TERRAIN, Segmenter, decode
from rovia.synthetic import terrain
from rovia.train import segmentation_loss


def test_metrics_by_hand():
    truth = torch.tensor([[0, 0, 1, 1, 255, 2]])
    guess = torch.tensor([[0, 1, 1, 1, 3, 2]])
    result = scores(confusion(guess, truth, 4))
    assert result["accuracy"] == pytest.approx(4 / 5)
    assert result["iou"][:3] == pytest.approx([1 / 2, 2 / 3, 1.0])
    assert np.isnan(result["iou"][3])  # class 3 only appears where there is no label
    assert result["miou"] == pytest.approx((1 / 2 + 2 / 3 + 1) / 3)


def test_reliability_of_a_perfectly_calibrated_model():
    r = Reliability(bins=10)
    truth = torch.zeros(100, dtype=torch.uint8)
    guess = torch.tensor([0] * 75 + [1] * 25)
    r.update(torch.full((100,), 0.75), guess, truth)
    assert r.result()["ece"] == pytest.approx(0, abs=1e-9)
    assert r.result()["coverage"][0]["coverage"] == 1


@pytest.mark.parametrize("name", ["scratch", "resnet18", "mobilenet_v3_large"])
def test_model_shapes(name):
    model = Segmenter(name, pretrained=False).eval()
    with torch.no_grad():
        logits = model(torch.rand(2, 1, 64, 96))
    assert logits.shape == (2, CHANNELS, 64, 96)
    split = len(model.encoder_parameters()) + len(model.decoder_parameters())
    assert split == len(list(model.parameters()))


def test_model_ignores_exposure():
    model = Segmenter("scratch").eval()
    image = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(image), model(image * 0.4 + 0.1), atol=2e-2)


def test_decode_marks_out_of_range():
    logits = torch.zeros(1, CHANNELS, 1, 2)
    logits[0, 2, 0, :] = 5.0
    logits[0, TERRAIN, 0, :] = torch.tensor([-4.0, 4.0])
    classes, confidence = decode(logits)
    assert classes.tolist() == [[[2, 4]]]
    assert (confidence > 0.9).all()


@pytest.mark.parametrize("kind", ["ce", "weighted", "dice"])
def test_loss_ignores_unlabelled_pixels(kind):
    logits = torch.randn(1, CHANNELS, 8, 8)
    target = torch.randint(0, 4, (1, 8, 8), dtype=torch.uint8)
    target[0, 0] = 255
    changed = logits.clone()
    changed[:, :, 0] += torch.randn(CHANNELS, 8) * 10
    assert segmentation_loss(logits, target, kind) == pytest.approx(segmentation_loss(changed, target, kind).item())
    empty = torch.full_like(target, 255)
    assert torch.isfinite(segmentation_loss(logits, empty, kind))


def test_augment_keeps_image_and_labels_together():
    # Each class gets its own grey level, so after any movement the grey level must still tell the class.
    torch.manual_seed(0)
    _, mask = terrain(3, size=128)
    target = torch.from_numpy(mask)[None].repeat(8, 1, 1)
    images = (target.float()[:, None] + 1) / 6
    moved, labels = augment(images, target)
    for image, label in zip(moved, labels, strict=True):
        levels = [image[0][label == k].median().item() for k in range(5) if (label == k).sum() > 50]
        assert levels == sorted(levels) and len(levels) >= 3
    assert set(labels.unique().tolist()) <= {0, 1, 2, 3, 4, 255}


def test_resize_does_not_invent_classes():
    target = torch.full((1, 512, 512), 3, dtype=torch.uint8)
    target[:, :, ::2] = 0
    image, small = resize(torch.full((1, 1, 512, 512), 255, dtype=torch.uint8), target, 256)
    assert image.max() == 1 and small.shape == (1, 256, 256)
    assert set(small.unique().tolist()) <= {0, 3}


def test_file_names():
    assert parse_msl("NLA_397586934EDR_F0010008AUT_04096M1") == (397586934, "001", "0008")
    with pytest.raises(ValueError):
        parse_msl("something_else")


def test_a_small_model_can_learn():
    torch.manual_seed(0)
    image, mask = terrain(1, size=64, rocks=6)
    x, y = torch.from_numpy(image)[None, None], torch.from_numpy(mask)[None]
    model = Segmenter("scratch")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        loss = segmentation_loss(model(x), y)
        first = first or loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < first * 0.35


def test_augmentation_grid_keeps_full_precision():
    # Half precision moved the sampling points by up to a pixel at 512 x 512.
    images = torch.linspace(0, 1, 512).view(1, 1, 1, 512).repeat(2, 1, 512, 1)
    target = torch.zeros(2, 512, 512, dtype=torch.uint8)
    torch.manual_seed(1)
    expected, _ = augment(images, target)
    torch.manual_seed(1)
    with torch.autocast("cpu", torch.bfloat16):
        actual, _ = augment(images, target)
    assert torch.allclose(expected, actual, atol=1e-4)
