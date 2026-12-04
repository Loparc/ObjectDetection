import os, pickle, json
import numpy as np
import xml.etree.ElementTree as ET

script_dir = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(script_dir, ".."))
ANNOTATIONS_DIR = "/dtu/datasets1/02516/potholes/annotations"
SPLITS_JSON = os.path.join(ROOT_DIR, "data_extraction", "splits.json")

IOU_THRESHOLD = 0.5
N_PROPOSALS = 1500
SEED = 42
OUTPUT_JSON = os.path.join(script_dir, f"proposals_labeled_N{N_PROPOSALS}.json")


def read_gt(xml_file):
    root = ET.parse(xml_file).getroot()
    boxes = []
    for obj in root.iter('object'):
        b = obj.find("bndbox")
        boxes.append([int(b.find("xmin").text), int(b.find("ymin").text),
                      int(b.find("xmax").text), int(b.find("ymax").text)])
    return boxes


def get_box_area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def get_vectorized_IOU(ground_truth, proposals):
    N = len(ground_truth)
    M = len(proposals)
    iou_matrix = np.zeros((N, M))
    for i in range(N):
        for j in range(M):
            truth_box = ground_truth[i]
            proposal = proposals[j]
            intersection = [0, 0, 0, 0]
            intersection[0] = max(truth_box[0], proposal[0])
            intersection[1] = max(truth_box[1], proposal[1])
            intersection[2] = min(truth_box[2], proposal[2])
            intersection[3] = min(truth_box[3], proposal[3])

            if intersection[2] <= intersection[0] or intersection[3] <= intersection[1]:
                intersection_area = 0
            else:
                intersection_area = get_box_area(intersection)

            union_area = get_box_area(truth_box) + get_box_area(proposal) - intersection_area
            if union_area <= 0:
                continue
            iou_matrix[i, j] = intersection_area / union_area
    return iou_matrix


with open(SPLITS_JSON) as f:
    train_names = set(json.load(f)["train"])

rng = np.random.default_rng(SEED)
labeled = {}
total_gt, recalled_gt = 0, 0            # all images
total_gt_tr, recalled_gt_tr = 0, 0      # training images only

for name in sorted(results):
    boxes = np.asarray(results[name])[:, :4]              # (M, 4) [xmin, ymin, xmax, ymax], drop old label

    # keep N random proposals per image (same seed -> same selection every run)
    if len(boxes) > N_PROPOSALS:
        keep = np.sort(rng.choice(len(boxes), N_PROPOSALS, replace=False))
        boxes = boxes[keep]

    gt = read_gt(os.path.join(ANNOTATIONS_DIR, name + ".xml"))
    iou = get_vectorized_IOU(gt, boxes)                   # (n_gt, N)
    labels = (iou.max(axis=0) >= IOU_THRESHOLD).astype(np.int32)   # 1 pothole, 0 background
    labeled[name] = np.column_stack([boxes, labels])      # (N, 5): xmin, ymin, xmax, ymax, label

    # recall: GT boxes covered by at least one proposal with IoU >= threshold
    n_recalled = int((iou.max(axis=1) >= IOU_THRESHOLD).sum())
    total_gt += len(gt)
    recalled_gt += n_recalled
    if name in train_names:
        total_gt_tr += len(gt)
        recalled_gt_tr += n_recalled

# one candidate per line
with open(OUTPUT_JSON, "w") as f:
    f.write("{\n")
    for k, (name, v) in enumerate(labeled.items()):
        f.write(f'  "{name}": [\n')
        f.write(",\n".join("    " + json.dumps(c) for c in v.tolist()))
        f.write("\n  ]" + (",\n" if k < len(labeled) - 1 else "\n"))
    f.write("}\n")

total = sum(len(v) for v in labeled.values())
pos = sum(int(v[:, 4].sum()) for v in labeled.values())
print(f"{len(labeled)} images, {total} candidates, {pos} pothole ({100 * pos / total:.2f}%)")
print(f"Recall @ IoU >= {IOU_THRESHOLD}, N = {N_PROPOSALS}: "
      f"train {recalled_gt_tr / total_gt_tr:.4f} | all images {recalled_gt / total_gt:.4f}")
print(f"Saved: {OUTPUT_JSON}")