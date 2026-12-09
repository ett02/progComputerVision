"""Test end-to-end dei moduli ViTPose, loss, dataset, calibrazione box, pipeline e schema JSON."""
import numpy as np
import torch

from scripts.validate_json import validate_predictions
from src.constants import NUM_KEYPOINTS, TRAIN_IMG_DIR, TRAIN_PKL
from src.dataset import PoseDataset, get_split, load_annotations
from src.decoding import predict_heatmaps
from src.detector import apply_box_calibration, fit_box_calibration
from src.losses import JointsMSELoss, JointsOHKMMSELoss, build_loss
from src.models import ViTPose, param_groups_lrd, resize_pos_embed
from src.pipeline import TopDownPipeline


def test_vitpose_shapes_and_lrd():
    for in_sz, hm_sz in [((256, 192), (64, 48)), ((384, 288), (96, 72))]:
        m = ViTPose(img_size=in_sz, num_joints=NUM_KEYPOINTS, drop_path_rate=0.1)
        x = torch.randn(2, 3, *in_sz)
        y = m(x)
        assert y.shape == (2, NUM_KEYPOINTS, *hm_sz)

    m = ViTPose(img_size=(256, 192))
    groups = param_groups_lrd(m, base_lr=1e-3, weight_decay=0.1, layer_decay=0.75)
    lrs = sorted({round(g["lr"], 8) for g in groups})
    assert len(lrs) == 14  # patch(0) + 12 blocchi + head(13)
    assert np.isclose(max(lrs), 1e-3)
    assert any(g["weight_decay"] == 0.0 for g in groups)

    # resize pos embed 14x14 (MAE 224) -> 16x12 e 24x18
    pe = torch.randn(1, 14 * 14 + 1, 768)
    assert resize_pos_embed(pe, (14, 14), (16, 12)).shape == (1, 16 * 12 + 1, 768)
    assert resize_pos_embed(pe, (14, 14), (24, 18)).shape == (1, 24 * 18 + 1, 768)


def test_losses_masking_and_ohkm():
    pred = torch.ones(2, 16, 8, 8)
    target = torch.zeros(2, 16, 8, 8)
    w = torch.zeros(2, 16)
    assert JointsMSELoss()(pred, target, w).item() == 0.0

    w[:, :8] = 1.0
    mse = JointsMSELoss()(pred, target, w).item()
    ohkm = JointsOHKMMSELoss(topk=8)(pred, target, w).item()
    # Tutti gli 8 attivi hanno loss 0.5, gli 8 mascherati 0 -> mse=0.25, ohkm(top8)=0.5
    assert np.isclose(mse, 0.25) and np.isclose(ohkm, 0.5)
    assert build_loss({"name": "mse+ohkm", "topk": 8})(pred, target, w).item() > mse


def test_pose_dataset_real_samples():
    df = load_annotations(TRAIN_PKL)
    tr, va, _ = get_split(df)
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

        def predict_image(self, image, conf=None, iou=None):
            return self.box.copy(), np.array([0.95], dtype=np.float32)

    df = load_annotations(TRAIN_PKL)
    row = df.iloc[0]
    model = ViTPose(img_size=(256, 192), drop_path_rate=0.0).eval()
    hm = predict_heatmaps(model, torch.randn(1, 3, 256, 192), flip_test=True, amp_dtype=None)
    assert hm.shape == (1, 16, 64, 48)

    pipe = TopDownPipeline(
        detector=_DummyDet(row["bbox"]),
        pose_model=model,
        input_size=(256, 192),
        heatmap_size=(64, 48),
        flip_test=True,
        decode_method="dark",
        device=torch.device("cpu"),
        amp_dtype=None,
    )
    out = {row["image_name"]: pipe.predict_image(TRAIN_IMG_DIR / row["image_name"])}
    errs = validate_predictions(out, expected_images=[row["image_name"]])
    assert errs == []


def test_box_calibration():
    gt = {"a.jpg": np.array([[100.0, 100.0, 220.0, 340.0]])}
    pr = {"a.jpg": np.array([[110.0, 120.0, 210.0, 320.0]])}
    cal = fit_box_calibration(gt, pr, iou_thr=0.5)
    fixed = apply_box_calibration(pr["a.jpg"], cal)
    assert np.allclose(fixed, gt["a.jpg"], atol=1e-3)
