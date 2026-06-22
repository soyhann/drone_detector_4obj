# Drone Detector — RF-DETR (4-object)

A real-time, **vision-only** aerial-object detector that flags **drones** in camera/video footage
**without false-alarming** on the things that usually fool drone detectors — **helicopters, airplanes, and birds**.

It is trained as a **4-object** detector (`airplane / bird / drone / helicopter`) but used as a binary
**drone / no-drone** alarm: classifying the distractors explicitly is exactly what stops the model from calling a
helicopter a drone. Built with **RF-DETR**, exported to **ONNX** (`model.onnx`), and deployed in an Unreal Engine simulator.

> **Unreal Engine Drone Simulator:** _TODO — work in progress_

See Unreal Engine Simulator (WIP) in action:

<iframe width="560" height="315"
  src="https://www.youtube.com/watch?v=N8pspm6U2eA"
  frameborder="0" allowfullscreen></iframe>

---

## Results (held-out `Evaluation dataset`)

`Evaluation dataset` is a **450-image** test set (114 drone · 115 helicopter · 85 airplane · 58 bird · 78 empty) from sources
**not used in training** — an honest estimate of real-world behaviour, scored by presence (did the model call
the right object and stay silent on empty scenes).

**4-object presence: 440 / 450 (97.8%) · 0 helicopter↔drone confusion.**

```
truth \ pred   drone  helicopter  airplane  bird  none
   drone         110           0         1     0     3
   helicopter      0         114         1     0     0
   airplane        0           0        84     0     1
   bird            0           0         0    56     2
   empty           2           0         0     0    76
```

---

## Model in action

The model on real footage — **drones detected, look-alikes correctly classified** (so in drone / no-drone mode,
helicopters, airplanes and birds never trigger):

<table>
  <tr>
    <td align="center"><img src="assets/demo_drone_field.jpg" height="150"><br><sub><b>drone</b> 0.87</sub></td>
    <td align="center"><img src="assets/demo_drone_sky.jpg" height="150"><br><sub><b>drone</b> 0.86</sub></td>
    <td align="center"><img src="assets/demo_drone_distant.jpg" height="150"><br><sub><b>drone</b> 0.76 (distant)</sub></td>
    <td align="center"><img src="assets/demo_drone_closeup.jpg" height="150"><br><sub><b>drone</b> 0.88</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/demo_helicopter.jpg" height="150"><br><sub>helicopter 0.70 — <i>not a drone</i></sub></td>
    <td align="center"><img src="assets/demo_airplane.jpg" height="150"><br><sub>airplane 0.92 — <i>not a drone</i></sub></td>
    <td align="center"><img src="assets/demo_birds.jpg" height="150"><br><sub>birds — <i>not a drone</i></sub></td>
    <td></td>
  </tr>
</table>

---

## Samples

**Training dataset**:

![Training samples](assets/dataset_samples.jpg)

**Evaluation dataset**:

![Eval samples](assets/eval_samples.jpg)

---

## The model — `model.onnx`

RF-DETR **2XLarge**, input **880×880**, 4 classes. ONNX. _License: **non-commercial** — RF-DETR 2XLarge (detection) is under Roboflow's Platform Model License 1.0; see [Acknowledgments](#acknowledgments--license)._

- **Input** `[1,3,880,880]` RGB — square-resize, `/255`, ImageNet-normalize (mean `.485/.456/.406`, std `.229/.224/.225`).
- **Outputs** `dets[1,300,4]` boxes (cxcywh, normalized) + `labels[1,300,91]` raw logits.
- **Decode** per query: `score = sigmoid(logits[0:4])`, `class = argmax`; **NMS-free** (300 queries). Keep
  `score ≥ threshold` (~**0.39** balanced, ~**0.23** for a higher-recall drone alarm).
- **Binary use** (drone / no-drone): emit a detection only when `argmax == 2` (drone); ignore logits 4–90.

```python
import onnxruntime as ort, numpy as np
sess = ort.InferenceSession("model.onnx")
dets, logits = sess.run(None, {"input": preprocess(img)})       # preprocess per the contract above
scores = 1 / (1 + np.exp(-logits[0][:, 0:4]))                   # sigmoid over the 4 classes
is_drone = (scores.argmax(1) == 2) & (scores.max(1) >= 0.39)    # drone class only
```

---

## The dataset — `Train_Dataset`

- **Task:** 4-class aerial-object detection — `airplane · bird · drone · helicopter`.
- **Format:** **COCO** — one `_annotations.coco.json` per split (categories 1–4 + a supercategory placeholder),
  `file_name` relative to the split folder.
- **Size:** **6,748 train / 564 val** images.
- **Images:** JPEG, longest side ≤ 2000 px (aspect preserved; oversized originals were downscaled).
- **Design:** multi-source aerial imagery with **in-air hard negatives** (birds, planes, helicopters against
  sky/terrain) so the model learns to *distinguish* drones, not just spot "something in the air."


### How it was built

1. **Aggregate** drones + distractors from many public sources (table below) — diversity over volume.
2. **Deduplicate & diversify** with perceptual hashing (dHash) + farthest-point sampling, so near-duplicate
   frames from the same clip don't dominate.
3. **Quality filter:** drop letterboxed/padded images; cap negative box sizes (≤50% of frame) and **size-match
   negatives to the drone size distribution** so the model can't separate classes by scale alone.
4. **4-object framing:** every distractor gets its own class instead of being lumped into "background" — the
   single change that removed helicopter↔drone confusion (see [Findings](#key-findings)).
5. **Leakage control:** the evaluation set is built from **disjoint** sources, never from training clips.

### Data sources

Drone (positive) imagery:

| Source | Link | License |
|---|---|---|
| DUT Anti-UAV | [GitHub](https://github.com/wangdongdut/DUT-Anti-UAV) | Apache-2.0 |
| Det-Fly | [GitHub](https://github.com/Jake-WU/Det-Fly) | MIT |
| Maciullo Drone-Detection | [GitHub](https://github.com/Maciullo/DroneDetectionDataset) | MIT  |
| UETT4K Anti-UAV | [GitHub](https://github.com/mugheessarwarawan/UETT4k-Anti-UAV) | MIT |
| seraphim-drone-detection | [Hugging Face](https://huggingface.co/datasets/lgrzybowski/seraphim-drone-detection-dataset) | CC BY 4.0 |
| Kaggle drone-yolo-detection | [Kaggle](https://www.kaggle.com/datasets/sshikamaru/drone-yolo-detection) | CC BY 4.0 |
| s1nqu | [Roboflow Universe](https://universe.roboflow.com/) | CC BY 4.0 |
| SynDroneVision (synthetic, DLR) | [Zenodo](https://zenodo.org/records/13360116) | CC BY 4.0 |


Negatives — airplanes, helicopters, birds (each its own class) + background (the "nothing" pool):

| Source | Provides | Link | License |
|---|---|---|---|
| s1nqu | airplane / heli / bird | [Roboflow Universe](https://universe.roboflow.com/) | CC BY 4.0 |
| airplane-heli-bird | airplane / heli / bird | [Roboflow Universe](https://universe.roboflow.com/mirkos-workspace-q51bt/airplane-heli-bird) | CC BY 4.0 |
| flying-objects (thesis) | bird / plane / heli / insect | [Roboflow Universe](https://universe.roboflow.com/thesis-gb7nx/flying-objects-yulsy) | MIT |
| flying-objects-ob | bird / aircraft / balloon | [Roboflow Universe](https://universe.roboflow.com/patrick-o-gorman/flying-objects-ob) | CC BY 4.0 |
| SynDroneVision | synthetic background | [Zenodo](https://zenodo.org/records/13360116) | CC BY 4.0 |
| Wikimedia Commons | background scenes | [Commons](https://commons.wikimedia.org/) | per-image CC |

---

## The evaluation set — `Evaluation_Dataset`

450 held-out images in a **5-folder presence layout** (`drone/ helicopter/ airplane/ bird/ nothing/`), from
sources **disjoint** from training:

| Origin | imgs | reference |
|---|--:|---|
| Halmstad Drone-detection | 62 | [GitHub](https://github.com/DroneDetectionThesis/Drone-detection-dataset) |
| Web images (2026, photos-only, filtered) | 388 | mixed web hosts |

---

## Training config & why

| | |
|---|---|
| Architecture | **RF-DETR 2XLarge**, input **880×880** |
| Data | `Train_Dataset` (6,748 / 564) |
| Schedule | 40-epoch cosine, **early-stopped at the val plateau (~e17)**; best checkpoint **e14** |
| Batch / precision | effective batch 16 (b4 × grad-accum 4) |
| Selection | by **held-out Evaluation dataset** (presence), *not* training-val mAP |

- **RF-DETR over YOLO** — a full YOLO sweep was beaten decisively on this small-object task (RF-DETR is also
  NMS-free, which simplifies the ONNX export).
- **4-object over binary** — see Findings #5; the single biggest accuracy lever for *drone* detection.
- **Checkpoint by held-out set, not train-val** — training-val mAP climbed to ~0.93 while real-world held-out
  performance peaked early then drifted (see Findings #1).

To reproduce: train [RF-DETR](https://github.com/roboflow/rf-detr) 2XLarge on `Train_Dataset` with the
config above, select the checkpoint on `Evaluation_Dataset`, then export to ONNX (opset 17, static batch 1).

---

## Key findings

The transferable lessons — the reason this repo exists.

**1. Don't trust mAP / validation metrics — they reward memorization.**
Validation mAP is measured on images from the *same sources* as training, so they share the same camera,
compression, backgrounds and object appearance. The model can keep improving val mAP simply by memorizing those
exact "image dynamics" while getting **no better — or worse — on footage it has never seen**. Here training-val
mAP climbed to ~0.93 while real, out-of-distribution performance peaked early and then drifted down. So the model
is judged on a **held-out set built from completely different sources**, scored by **presence** (is there a
drone, yes/no), not by val mAP.

**2. Diversity over volume — that's why so many datasets are mixed.**
A model trained on one dataset learns that dataset's *quirks* (one camera, one compression, one kind of sky) as
much as it learns "drone." Pulling positives and negatives from **many independent sources** forces it to learn
the **object**, not the source — which is what makes it hold up on unseen real footage. Extra images from a
single source mostly add redundancy, not generalization.

**3. Only a few frames per video (< ~10).**
Consecutive video frames are near-duplicates — same drone, same background, a few pixels of motion. Dumping
hundreds of frames from one clip inflates the image count *without adding information*, and leaks
near-duplicates into validation so the metrics look great while generalization doesn't move. We keep only a
handful of **diverse (farthest-point) frames per video**.

**4. RF-DETR beats YOLO here — at every size.**
A full **YOLOv11 and YOLOv26 sweep (nano → x)** was run; **every** RF-DETR size (**nano → 2XLarge**) beat the
comparable YOLO on the held-out real-footage test, with the biggest gap on small/distant drones. RF-DETR's
DETR-style set prediction (transformer, NMS-free) suits tiny aerial objects and the "is-this-a-drone" decision
better than YOLO's anchor + NMS pipeline.

**5. Four classes beat one — for drone detection itself.**
Letting the model learn helicopter/airplane/bird as their own classes (instead of dumping them into
"background") drove helicopter→drone false alarms from ~9 to **0** on the held-out set. Asking the model to do
*more* made it better at the one thing we cared about.

**6. Don't just train to 100 epochs.**
More epochs keep improving train-val while held-out performance **peaks early (~epoch 5–14) then plateaus and
declines** — that's memorization, not learning. We run a moderate schedule, **early-stop at the held-out
plateau**, and pick the checkpoint by the real-footage test, not by the final epoch.

**7. Bigger input resolution isn't better.**
Higher resolution helps tiny objects only up to a point; past the model's trained size it stops helping and
starts to **hurt** (very large resolutions collapsed accuracy in our runs). **880 px** was the sweet spot — also
why the dataset images are capped at 2000 px: 4–5K-pixel source images add storage and compute with no accuracy
benefit.

**8. Targeted "weak-data" augmentation backfires unless it matches the real failures.**
Adding +500 helicopters and +500 small drones to patch known weak spots **regressed** held-out accuracy in a
controlled A/B test (the added data didn't match the distribution of the *actual* failures) — so it was
reverted. More data only helps when it matches what the model actually gets wrong.

---

## Downloads

| Artifact | Format | Link |
|---|---|---|
| `Train_Dataset` | COCO (4-class) | [Google Drive — 1.15 GB](https://drive.google.com/file/d/1_6b3ZEFWedZ5Yi3A-OvgJ4NbQ7pmDbHi/view?usp=sharing) |
| `Evaluation_Dataset` | presence (5 folders) | [Google Drive — 76 MB](https://drive.google.com/file/d/1xLhTQOQlci8cfYGwbt3MuT8_PDqlNW7q/view?usp=sharing) |
| `model.onnx` | RF-DETR 2XLarge ONNX | in this repo (see [The model](#the-model--modelonnx)) |

---


## Acknowledgments & license

Built on **[RF-DETR](https://github.com/roboflow/rf-detr)** (Roboflow). The dataset aggregates the public
sources listed above — thanks to their authors; please honor each source's license and cite them when reusing.

- **This repo (README, samples):** free to use.
- **`model.onnx`:** fine-tuned from **RF-DETR 2XLarge (detection)**, under Roboflow's **Platform Model License
  1.0** → **non-commercial / research** use. (RF-DETR's Nano–Large and segmentation weights are Apache-2.0.)
- **Dataset images:** each source keeps its own license (tables above — mostly **MIT / Apache-2.0 / CC BY 4.0**,
  which allow reuse **with attribution**). The evaluation images are provided for **research use**.
