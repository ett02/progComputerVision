"""Costanti globali del progetto (ordine keypoint MPII: NON MODIFICARE)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PKL = DATA_DIR / "train.pkl"
TEST_PKL = DATA_DIR / "test.pkl"
TRAIN_IMG_DIR = DATA_DIR / "dataset" / "train"
TEST_IMG_DIR = DATA_DIR / "dataset" / "test"
SPLIT_DIR = DATA_DIR / "splits"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

MATRICOLA = "281116_280867"
SUBMISSION_PATH = OUTPUT_DIR / f"{MATRICOLA}.json"

NUM_KEYPOINTS = 16
KEYPOINT_NAMES = [
    "Right ankle", "Right knee", "Right hip", "Left hip", "Left knee", "Left ankle",
    "Pelvis", "Thorax", "Upper neck", "Head top",
    "Right wrist", "Right elbow", "Right shoulder", "Left shoulder", "Left elbow", "Left wrist",
]

FLIP_PAIRS = [(0, 5), (1, 4), (2, 3), (10, 15), (11, 14), (12, 13)]

SKELETON = [
    (0, 1), (1, 2), (2, 6), (6, 3), (3, 4), (4, 5),
    (6, 7), (7, 8), (8, 9),
    (7, 12), (12, 11), (11, 10),
    (7, 13), (13, 14), (14, 15),
]

# Keypoint "upper body" per la Half-Body augmentation
UPPER_BODY_IDS = [7, 8, 9, 10, 11, 12, 13, 14, 15]
LOWER_BODY_IDS = [0, 1, 2, 3, 4, 5, 6]

# Mapping COCO-17 -> MPII-16 (per inizializzare l'ultimo layer da ViTPose COCO).
# COCO: 0 nose,1 leye,2 reye,3 lear,4 rear,5 lsho,6 rsho,7 lelb,8 relb,9 lwri,10 rwri,
#       11 lhip,12 rhip,13 lkne,14 rkne,15 lank,16 rank
MPII_FROM_COCO = {
    0: 16, 1: 14, 2: 12, 3: 11, 4: 13, 5: 15,
    10: 10, 11: 8, 12: 6, 13: 5, 14: 7, 15: 9,
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def flip_index() -> list[int]:
    """Permutazione dei canali da applicare dopo un flip orizzontale."""
    idx = list(range(NUM_KEYPOINTS))
    for a, b in FLIP_PAIRS:
        idx[a], idx[b] = b, a
    return idx
