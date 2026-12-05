import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from CNN import load_vgg16
from data_extraction.proposal_dataset import ProposalDataset, PROPOSALS_JSON, SPLITS_JSON, read_gt
from NMS import apply_nms
from data_extraction.converter import read_content
DIR_TO_XML_FILE = "/dtu/datasets1/02516/potholes/annotations"
from pathlib import Path
# folder = Path(DIR_TO_XML_FILE)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

@torch.no_grad()
def get_all_proposals_classified(model, dataloader, device):
    model.eval()
    predictions = list()
    names = dataloader.dataset.image_names
    for data, target, box, idx in dataloader:
        # data, target = data.to(device), target.to(device)
        # output = model(data)
        # predictions.append((f"potholes{idx}", torch.softmax(output, dim=1)[:, 1], box))
        probs = torch.softmax(model(data.to(device)), dim=1)[:, 1]
        for p, b, i in zip(probs, box, idx):
            predictions.append((names[int(i)], p.item(), b.tolist()))
    return predictions

def get_ground_truth_boxes():
    image_names = json.load(open(SPLITS_JSON))['test']
    gt: dict[str, np.ndarray] = {
        str(image_name): np.asarray(
            read_gt(f"{DIR_TO_XML_FILE}/{image_name}.xml"), dtype=np.int32
        ).reshape(-1, 4)
        for image_name in image_names
    }
    return gt

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0

def computing_AP(preds, gts, iou_threshold=0.5):
    n_gt = sum(len(v) for v in gts.values())
    matched = {k: [False] * len(v) for k, v in gts.items()}
    preds = sorted(preds, key=lambda p: -p[1])

    tp = np.zeros(len(preds)); fp = np.zeros(len(preds))
    for i, (img, score, box) in enumerate(preds):
        best_iou, best_j = 0, -1
        for j, g in enumerate(gts.get(img, [])):
            o = iou(box, g)
            if o > best_iou:
                best_iou, best_j = o, j
        if best_iou >= iou_threshold and not matched[img][best_j]:
            tp[i] = 1
            matched[img][best_j] = True
        else:
            fp[i] = 1
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    recall = tp / max(n_gt, 1)
    precision = tp / np.maximum(tp + fp, 1e-9)

    # all-point interpolation
    mrec = np.concatenate(([0.], recall, [1.]))
    mpre = np.concatenate(([0.], precision, [0.]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
        



if __name__ == '__main__':
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing on device: {device}")

    OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'results')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(PROPOSALS_JSON) as f:
        proposals = json.load(f)
    dataset = ProposalDataset('test', proposals)
    del proposals

    dataloader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)

    model = load_vgg16(f"{SCRIPT_DIR}/balanced_25_best.pt").to(device)

    predictions = get_all_proposals_classified(model, dataloader, device)
    gts = get_ground_truth_boxes()

    assert set(p[0] for p in predictions) <= set(gts)
    print(len(predictions))
    print(f"first three {predictions[0]}, {predictions[1]}, {predictions[2]}\n")
    n_gt = sum(len(v) for v in gts.values())
    for thr in (0.3, 0.5, 0.75, 0.95):
        kept_predictions = apply_nms(predictions, iou_threshold=0.3, score_threshold=0.05)
        ap = computing_AP(kept_predictions, gts, thr)
        print(f"AP@{thr} = {ap:.4f} (GT boxes: {n_gt}, detections: {len(kept_predictions)})")



