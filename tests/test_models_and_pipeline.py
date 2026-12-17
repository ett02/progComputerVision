"""Test dei moduli ViTPose (Hugging Face), loss, dataset, pipeline e validatore JSON."""
import numpy as np
import torch

from src.constants import NUM_KEYPOINTS, TRAIN_IMG_DIR, TRAIN_PKL
from src.dataset import PoseDataset, get_split, load_annotations
from src.decoding import predict_heatmaps
from src.models import build_model
from src.pipeline import TopDownPipeline, validate_predictions
from src.train_pose import DEFAULT_CFG, EXPERIMENTS, get_cfg, pose_mse_loss


def test_vitpose_shapes():
    for in_sz, hm_sz in [((256, 192), (64, 48)), ((384, 288), (96, 72))]:
        m = build_model(in_sz, pretrained=False).eval()
        with torch.no_grad():
            y = m(torch.randn(2, 3, *in_sz)).heatmaps
        assert y.shape == (2, NUM_KEYPOINTS, *hm_sz)


def test_pose_mse_loss_masking():
    pred = torch.ones(2, 16, 8, 8)
    target = torch.zeros(2, 16, 8, 8)
    w = torch.zeros(2, 16)
    assert pose_mse_loss(pred, target, w).item() == 0.0  # tutto mascherato

    w[:, :8] = 1.0
    # 8 keypoint attivi con loss 0.5, 8 mascherati con 0 -> media = 0.25
    assert np.isclose(pose_mse_loss(pred, target, w).item(), 0.25)


def test_experiment_configs():
    assert set(EXPERIMENTS) == {"p1_b256_mse_coco", "p4_b384_mse_coco"}
    p4 = get_cfg("p4_b384_mse_coco")
    assert p4["input_size"] == (384, 288) and p4["heatmap_size"] == (96, 72)
    assert p4["input_size"][0] // 4 == p4["heatmap_size"][0]
    allowed = set(DEFAULT_CFG) | {"label"}
    assert all(set(o) <= allowed for o in EXPERIMENTS.values())


def test_pose_dataset_real_samples():
    tr, va, _ = get_split(load_annotations(TRAIN_PKL))
    ds_tr = PoseDataset(tr.head(10), TRAIN_IMG_DIR, train=True, input_size=(256, 192), heatmap_size=(64, 48))
    ds_va = PoseDataset(va.head(10), TRAIN_IMG_DIR, train=False, input_size=(256, 192), heatmap_size=(64, 48))
    for ds in (ds_tr, ds_va):
        s = ds[0]
        assert s["image"].shape == (3, 256, 192)
        assert s["target"].shape == (16, 64, 48)
        assert s["target_weight"].shape == (16,)
        assert torch.isfinite(s["image"]).all() and torch.isfinite(s["target"]).all()


def test_flip_predict_and_pipeline_schema():
    class _DummyDet:
        def __init__(self, box):
            self.box = np.asarray(box, dtype=np.float32).reshape(1, 4)

        def predict_images(self, paths, batch_size=16, desc=""):
            return {p.name: (self.box.copy(), np.array([0.95], dtype=np.float32)) for p in paths}

    row = load_annotations(TRAIN_PKL).iloc[0]
    model = build_model((256, 192), pretrained=False).eval()
    hm = predict_heatmaps(model, torch.randn(1, 3, 256, 192), flip_test=True, amp_dtype=None)
    assert hm.shape == (1, 16, 64, 48)

    pipe = TopDownPipeline(_DummyDet(row["bbox"]), model, (256, 192), (64, 48), device=torch.device("cpu"))
    out = pipe.predict_dataset([row["image_name"]], TRAIN_IMG_DIR)
    assert validate_predictions(out, expected_images=[row["image_name"]]) == []
    assert set(out[row["image_name"]]["0"]) == {"bbox", "scores", "keypoints"}


def test_validate_predictions_catches_errors():
    good = {"a.jpg": {"0": {"bbox": [0, 0, 10, 10], "scores": 0.9, "keypoints": [[1.0, 2.0]] * 16}}}
    assert validate_predictions(good, ["a.jpg"]) == []
    assert validate_predictions(good, ["a.jpg", "b.jpg"])                                       # immagine mancante
    bad = {"a.jpg": {"0": {"bbox": [0, 0, 10, 10], "scores": 0.9, "keypoints": [[1.0, 2.0]] * 15}}}
    assert validate_predictions(bad)                                                            # 15 keypoint
    nan = {"a.jpg": {"0": {"bbox": [0, 0, 10, 10], "scores": float("nan"), "keypoints": [[1.0, 2.0]] * 16}}}
    assert validate_predictions(nan)                                                            # score NaN
