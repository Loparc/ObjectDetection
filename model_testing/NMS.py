import numpy as np
from collections import defaultdict

def _nms_indices(boxes, scores, iou_threshold):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float)
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(-scores, kind="stable")
    order = order[(x2[order] > x1[order]) & (y2[order] > y1[order])] # drop degenerate boxes

    keep = []
    while len(order) > 0:
        best, rest = order[0], order[1:]
        keep.append(best)
        if len(rest) == 0:
            break

        inter_w = np.maximum(0.0, np.minimum(x2[best], x2[rest]) - np.maximum(x1[best], x1[rest]))
        inter_h = np.maximum(0.0, np.minimum(y2[best], y2[rest]) - np.maximum(y1[best], y1[rest]))
        inter = inter_w * inter_h
        iou = inter / (areas[best] + areas[rest] - inter)
        order = rest[iou <= iou_threshold]
    return np.array(keep, dtype=np.int64)

def apply_nms(predictions, iou_threshold=0.5, score_threshold=0.0, max_output=0):
    by_img = defaultdict(list)
    for img, score, box in predictions:
        if score >= score_threshold:
            by_img[img].append((score, box))

    out = []
    for img, items in by_img.items():
        scores = [s for s, _ in items]
        boxes = [b for _, b in items]
        keep = _nms_indices(boxes, scores, iou_threshold)
        if max_output:
            keep = keep[:max_output]
        out.extend((img, scores[k], boxes[k]) for k in keep)
    return out