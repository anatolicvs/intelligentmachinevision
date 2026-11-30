# ch10-object-detection

Notebook: `pora_solutions/ch10/exercises/object_detection.ipynb` (Problem 1 of chapter 10).
Chapter files: `third_party/_digests/pora/object-detection.md` and `third_party/_web/pora/object-detection.md`.
Review scripts: `pora_solutions/_notes/_review/ch10-object-detection/`.

## The idea

A classifier tells you what is in a picture. A detector also tells you where it is.
A detector is one function: a picture goes in, a list of detections comes out.
Each detection has three parts: a rectangle, a class name and a number that says how sure the network is.
You do not train a network in this exercise. You load two networks that other people trained.
Your work is the plumbing: give each network the input format it expects and read its output.
Then you draw the detections and remove the detections with a low score.

| Term | Meaning in this note |
|---|---|
| detection | One triple $`(b_i, c_i, s_i)`$ of Definition 10.1 (Section 10.1). |
| box | The rectangle $`b_i`$. Both detectors return corners `(x1, y1, x2, y2)` in pixels. |
| label | The class name $`c_i`$ as a string, for example `airplane`. |
| score | The confidence $`s_i \in [0, 1]`$. |
| threshold | The smallest score that the function `filter` keeps. |
| wrapper | The YOLOv5 `AutoShape` object that `torch.hub.load` returns. It adds preprocessing and NMS to the network. |

```mermaid
flowchart LR
    A["image, uint8 (3, H, W)"] --> B["fcos_resnet50: image / 255, list of images"]
    A --> C["yolo_v5: numpy (H, W, 3)"]
    B --> D["boxes (N, 4), scores (N,), labels N strings"]
    C --> D
    D --> E["filter: keep score >= threshold"]
    E --> F["draw_result: boxes and captions on a copy"]
    D --> F
```

Definition 10.1 writes a box as $`(x_i, y_i, w_i, h_i)`$. The two libraries return the two corners.
The conversion is $`x_2 = x_1 + w`$ and $`y_2 = y_1 + h`$ when $`(x, y)`$ is the top-left corner.

## Blocks

The notebook has four blocks. The table gives the order.

| Block | Function | Notebook part |
|---|---|---|
| 0 | `fcos_resnet50` | Exercise 1.1 |
| 1 | `yolo_v5` | Exercise 1.1 |
| 2 | `draw_result` | Exercise 1.2 |
| 3 | `filter` | Exercise 1.3 |

`tools/pora_check.py` counts only blocks 0 and 1, so `pora-solution` prints only these two.
Blocks 2 and 3 end with the line `Code ends here`. The tool looks for `YOUR CODE END`.
Read blocks 2 and 3 in the solution notebook itself.

### Block 0: fcos_resnet50 (Exercise 1.1)

| Item | Content |
|---|---|
| What the exercise asks | Evaluate one image with the pre-trained torchvision model `fcos_resnet50_fpn`. Return boxes, scores and label strings. |
| Approach | Build the model with the given weights. Call `model.eval()`. Convert the image with `weights.transforms()`. Call the model on a list with one image. Read the dictionary. Map each class index to its name. |
| Key formula | $`\mathcal{D} = \{(b_i, c_i, s_i)\}_{i=1}^{N}`$, Definition 10.1. |
| Chapter section | Section 10.1, "2D Object Detection Foundations". |

Definition 10.1 gives the output of each detector. It tells the robot what each object is, where it is and how sure the network is.

```math
\mathcal{D} = \{(\textcolor{#3078db}{b_i}, \textcolor{#3078db}{c_i}, \textcolor{#c05192}{s_i})\}_{i=1}^{\textcolor{#7d6cc4}{N}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{b_i} &\quad \textcolor{#3078db}{\textbf{box}\text{: position and size of object }i}
\\ \textcolor{#3078db}{c_i} &\quad \textcolor{#3078db}{\textbf{class}\text{: what object }i\text{ is}}
\\ \textcolor{#c05192}{s_i} &\quad \textcolor{#c05192}{\textbf{confidence score}\text{: how sure the detector is}}
\\ \textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{count}\text{: number of detections in the image}}
\end{aligned}
```

FCOS itself is not in the chapter. The source of the facts below is the torchvision docstring of `fcos_resnet50_fpn`.

| Fact | Value | Source |
|---|---|---|
| Input | A list of float tensors `(C, H, W)` in the range 0 to 1. | Docstring of class `FCOS`. |
| Output in evaluation mode | One dictionary per image with `boxes`, `labels`, `scores`. | Docstring of class `FCOS`. |
| Output in training mode | A dictionary of losses. No detections. | Docstring of class `FCOS`. |
| `weights.transforms()` | It only scales `uint8` to float 0 to 1. | Check "reference run": `image / 255` gives equal results. |
| Resize and mean, std normalization | The model does them itself. The short side becomes 800 pixels. | `model.transform`, `min_size = (800,)`. |
| Class names | `weights.meta["categories"]`, 91 entries, index 0 is `__background__`. | Printed in the review. |
| Score limit inside the model | 0.2. NMS at IoU 0.6. At most 100 detections per image. | `model.score_thresh`, `model.nms_thresh`, `model.detections_per_img`. |

The chapter names the family: one-stage detectors do localization and classification at the same time (Section 10.1).
The paper title in the docstring calls FCOS an "anchor-free" one-stage detector.
Section 10.1 names the choice between anchor-based and anchor-free methods as a basic design decision.

Common mistakes:

| Mistake | Effect | Seen in |
|---|---|---|
| The image goes in as float 0 to 255 (no division by 255). | No error. `airport.jpeg`: 24 detections, none at score 0.5 or more. Correct: 91 and 7. | `check_solution.py`, "mistake demo" |
| `model.eval()` is missing. | A new model is in training mode. `AssertionError: targets should not be none when in training mode`. | `mistakes_demo.py` |
| The image goes in without the list: `model(image)`. | `ValueError: images is expected to be a list of 3d tensors of shape [C, H, W]`. | `mistakes_demo.py` |
| The labels stay class indices. | `draw_bounding_boxes` needs strings. The signature promises `list[str]`. | Function signature |
| The names come from another list (the 80 YOLO names). | `airport.jpeg`: 91 of 91 names are wrong. The torchvision list has 91 entries and starts with `__background__`. | `mistakes_demo.py` |

### Block 1: yolo_v5 (Exercise 1.1)

| Item | Content |
|---|---|
| What the exercise asks | Evaluate one image with the YOLOv5 model that the given line loads from `torch.hub`. Return boxes, scores and label strings. |
| Approach | Convert the tensor `(3, H, W)` to a numpy array `(H, W, 3)`. Call the wrapper. Read the table `results.xyxy[0]`. Map each class index with `results.names`. |
| Key formula | Detection confidence, see below. |
| Chapter section | Section 10.1.3, "One-Stage Detection: YOLO". NMS: Section 10.1.2, "Non-maximum suppression and post-processing". |

The YOLO score of a box joins three numbers. The robot uses the score to decide which boxes to trust.

```math
\text{Detection Confidence} = \textcolor{#c05192}{P(\text{Class}_i \mid \text{Object})} \times \textcolor{#c05192}{P(\text{Object})} \times \textcolor{#c05192}{\text{IoU}(\text{pred}, \text{truth})}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{P(\text{Class}_i \mid \text{Object})} &\quad \textcolor{#c05192}{\textbf{class probability}\text{: class }i\text{, if the cell holds an object}}
\\ \textcolor{#c05192}{P(\text{Object})} &\quad \textcolor{#c05192}{\textbf{objectness}\text{: probability that the box holds an object}}
\\ \textcolor{#c05192}{\text{IoU}(\text{pred}, \text{truth})} &\quad \textcolor{#c05192}{\textbf{box quality}\text{: overlap of the predicted and the true box}}
\end{aligned}
```

The network has no ground truth at run time. It predicts one confidence number per box (Section 10.1.3).
Our reading: this number takes the place of $`P(\text{Object}) \times \text{IoU}`$. YOLOv5 calls it `obj_conf`.
YOLOv5 multiplies this number with the class probability: `x[:, 5:] *= x[:, 4:5]` in `utils/general.py` of the repository.
The review confirms it: each returned score equals this product for one raw network row.

| Fact | Value | Source |
|---|---|---|
| Columns of `results.xyxy[0]` | `x1, y1, x2, y2, score, class index` | Equal to `results.pandas().xyxy[0]` in the review. |
| Score limit inside the wrapper | 0.25. NMS at IoU 0.45. | `model.conf`, `model.iou`. |
| numpy or PIL input | The wrapper resizes, divides by 255, runs the network, runs NMS, scales the boxes back. | `AutoShape.forward` in `models/common.py`. |
| torch Tensor input | The wrapper passes it to the raw network. No preprocessing, no NMS. | Same function, first branch. |
| Device | The hub line selects the GPU when one is visible. `.cpu()` brings the table back. | `select_device` in `hubconf.py`. |
| Weights | The file `yolov5s.pt` in the exercise folder. No download of weights. | `attempt_download` finds the local file. |

Common mistakes:

| Mistake | Effect | Seen in |
|---|---|---|
| `model(image)` with the torch Tensor. | `ValueError: not enough values to unpack` for `(3, H, W)`. A batch `(1, 3, H, W)` gives raw rows `(1, rows, 85)`. | `check_solution.py`, "mistake demo" |
| No `.cpu()`. | The boxes stay on the GPU when the model uses one. A later `.numpy()` call on them raises an error. | Device row above. Not run: no usable GPU. |
| `results.xyxy` without `[0]`. | That is a list with one table per image, not a table. | Shape check |
| A BGR array from `cv2.imread`. | The wrapper expects RGB. No error. `airport.jpeg`: the scores 0.76, 0.75, 0.69 become 0.85, 0.68, 0.67. | `mistakes_demo.py` |

Three facts about the given hub line. The line is outside the block, so the solution cannot change it.

| Fact | Effect | What to do |
|---|---|---|
| torch 2.15 asks a trust question for a repository that is new to the hub folder. | In Jupyter you get an input field. A run without a keyboard stops with an error. | Answer `y` one time. After that the repository is in the hub folder. |
| The line selects the GPU by itself. The torch build of the `pora` environment has no code for the Tesla V100. | `CUDA error: no kernel image is available for execution on the device`. | Start Jupyter with `CUDA_VISIBLE_DEVICES=` (empty) on a V100 node. YOLOv5s needs about 0.08 s on the CPU. |
| The line loads the model again in each call. | Each call costs about 0.35 s extra on the CPU. | Accept it. The exercise gives this line. |

### Block 2: draw_result (Exercise 1.2)

| Item | Content |
|---|---|
| What the exercise asks | Return a copy of the image with the boxes, the labels and the scores drawn on it. |
| Approach | Build one caption per detection with `f"{label}: {score:.2f}"`. Call `draw_bounding_boxes(image, boxes, labels=captions, colors="red", width=2)`. |
| Key formula | No formula. The function shows the triple $`(b_i, c_i, s_i)`$ of Definition 10.1. |
| Chapter section | Section 10.1. |

`draw_bounding_boxes` needs a `uint8` image `(3, H, W)` and boxes as corners `(x1, y1, x2, y2)`.
Both detectors return this box format, so no conversion is necessary.

Common mistakes:

| Mistake | Effect |
|---|---|
| `labels=labels` without the scores. | The picture shows the class but not the score. The exercise asks for both. |
| Boxes as `(x, y, w, h)`. | torchvision reads them as corners. It raises `ValueError` when `w < x`. If not, the rectangle is in the wrong place. |
| The code expects that the input image changes. | The function returns a new tensor. The input stays as it is. |

### Block 3: filter (Exercise 1.3)

| Item | Content |
|---|---|
| What the exercise asks | Keep the detections with a score at or above the threshold. Return boxes, labels and scores. |
| Approach | `mask = scores >= threshold`. Index the two tensors with the mask. Filter the label list with a loop over `zip(labels, mask)`. |
| Key formula | $`\mathcal{D}_\tau = \{(b_i, c_i, s_i) \in \mathcal{D} : s_i \geq \tau\}`$ with the score $`s_i \in [0, 1]`$ of Definition 10.1. |
| Chapter section | Section 10.1. |

The function `filter` keeps only the detections that the robot can trust.

```math
\mathcal{D}_\tau = \{(b_i, c_i, s_i) \in \mathcal{D} : \textcolor{#c05192}{s_i} \geq \textcolor{#7d6cc4}{\tau}\}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{s_i} &\quad \textcolor{#c05192}{\textbf{confidence score}\text{: how sure the detector is}}
\\ \textcolor{#7d6cc4}{\tau} &\quad \textcolor{#7d6cc4}{\textbf{threshold}\text{: the smallest score that stays}}
\end{aligned}
```

The set $`\mathcal{D}_\tau`$ is our notation. The book gives the score and the exercise text gives the threshold.
The function returns inside the block, because the notebook has no `return` line after the block.
The order `boxes, labels, scores` matches the call `draw_result(image, *filter(...))` in the notebook.

Common mistakes:

| Mistake | Effect |
|---|---|
| `labels[mask]`. | A Python list has no mask index. `TypeError: only integer tensors of a single element can be converted to an index`. |
| The order `boxes, scores, labels` (as the detectors return). | `draw_result` gets the scores as labels. `ValueError: Unknown format code 'f' for object of type 'str'`. |
| `>` in place of `>=`. | A score equal to the threshold disappears. The hint in the notebook uses `>=`. |
| The code filters only the scores. | Boxes and labels no longer belong to the same detection. |

## Verification

Four scripts give the numbers. Run them from the repository root.
The folder in `HUB` must hold the YOLOv5 repository (see the trust question above).

```bash
# Run from the repository root.
HUB="$HOME/.cache/torch/hub"
REVIEW=pora_solutions/_notes/_review/ch10-object-detection
CUDA_VISIBLE_DEVICES= .pixi/envs/pora/bin/python $REVIEW/check_solution.py "$HUB"
CUDA_VISIBLE_DEVICES= .pixi/envs/pora/bin/python $REVIEW/mistakes_demo.py "$HUB"
CUDA_VISIBLE_DEVICES= .pixi/envs/pora/bin/python $REVIEW/time_models.py "$HUB"
TORCH_HOME="$HOME/.cache/torch" CUDA_VISIBLE_DEVICES= .pixi/envs/pora/bin/python $REVIEW/run_variants.py
```

The review run used a temporary hub folder in place of `~/.cache/torch/hub`.
`check_solution.py` runs the notebook functions unchanged. It prints 41 checks. All 41 pass.
`mistakes_demo.py` prints the error or the wrong result of each common mistake in this note.
The logs of the review run are in `out/check_solution.log` and `out/mistakes_demo.log`.
The table groups them. "x 3" means one check per test image.

| Check | Expected | Got | Pass |
|---|---|---|---|
| Notebook run with `run-one` | `"ok": true` | `"ok": true`, 3 plots | Yes |
| "Done when" of `TEACHING.md`: two detectors draw boxes on the three test images (`run_variants.py`) | 6 notebook runs without error, 3 plots each | 6 of 6 runs ok, 3 plots each | Yes |
| FCOS output format (x 3) | Boxes `(N, 4)` inside the image, `x1 < x2`, `y1 < y2`. Scores in $`[0, 1]`$, high to low. `N` strings. | N = 91, 16, 100. All conditions true. | Yes |
| FCOS against a reference run: second model object, preprocessing by hand `image / 255`, names by index (x 3) | Same boxes (0.001 pixel), scores (0.00001), names | Equal for all three images | Yes |
| FCOS classes at score 0.5 or more contain what the picture shows (x 3) | `airplane`; `car`; `dog` and `person` | `airplane, truck`; `car`; `dog, handbag, person` | Yes |
| YOLOv5 output format (x 3) | Boxes `(N, 4)` inside the image. Scores in $`[0.25, 1]`$. `N` strings. CPU tensors. | N = 7, 3, 14. All conditions true. | Yes |
| YOLOv5 against the library table `results.pandas().xyxy[0]` (x 3) | Same names, scores, boxes | Equal for all three images | Yes |
| YOLOv5: our numpy array against the file path input of the library (x 3) | Pixel difference to the PIL decode 2 or less. Each detection found again. | Pixel difference 0. 7 of 7, 3 of 3, 14 of 14. | Yes |
| YOLOv5 score is $`P(\text{object}) \times P(\text{class} \mid \text{object})`$ of one raw row, Section 10.1.3 (x 3) | Largest gap below 0.0001 | Largest gap 0.0 | Yes |
| YOLOv5 with a torch Tensor input | Raw rows `(1, rows, 85)`, no detections | Tensor `(1, 6300, 85)` | Yes |
| YOLOv5 classes at score 0.5 or more contain what the picture shows (x 3) | `airplane`; `car`; `dog` and `person` | `airplane`; `car`; `dog, person` | Yes |
| Cross-check: the top FCOS detection is also a YOLOv5 detection, same name, IoU 0.5 or more (x 3) | Found | `airplane 0.75`, `car 0.88`, `person 0.80`: found | Yes |
| Cross-check: share of FCOS detections at score 0.5 or more that YOLOv5 also finds | 0.5 or more | 22 of 25 = 0.88 | Yes |
| `draw_result`: caption for label `cube`, score 0.876 | `cube: 0.88` | `cube: 0.88` | Yes |
| `draw_result`: red frame of a box 81 x 61 pixels, width 2 | $`81 \cdot 61 - 77 \cdot 57 = 552`$ red pixels | 552 of 552 | Yes |
| `draw_result`: pixels outside the box, the box centre, the input image | 0 changed, value 50, unchanged | 0 changed, value 50, unchanged | Yes |
| `draw_result` with zero boxes | The image comes back, no error | Equal to the input, 1 warning of torchvision | Yes |
| `filter`: scores 0.9, 0.5, 0.49, 0.1 and threshold 0.5 | Labels `a, b`. The score 0.5 stays. | Labels `a, b`, scores 0.9 and 0.5 | Yes |
| `filter`: threshold 0 and threshold 1.01 | All 4 kept. Then shapes `(0, 4)`, `[]`, `(0,)`. | As expected | Yes |
| `filter` against an index loop, thresholds 0.2 to 0.9 (x 3) | Equal. The count never rises. | Equal. `airport.jpeg`: 91, 24, 11, 7, 4, 3, 0, 0. | Yes |
| `filter` leaves its inputs unchanged | Equal to the copies | Equal | Yes |
| The run leaves the exercise folder unchanged | Same file list | Same file list | Yes |

The cross-check is the strongest test. Two networks from two code bases agree on name and place.
A wrong class list, a wrong box format or a wrong channel order would break this agreement.

Not tested: the YOLOv5 path on a GPU. The only GPU of the review node was a Tesla V100.

## What to look at in the output

| Output | What shows success |
|---|---|
| Plot 1 of the notebook | The plain picture `airport.jpeg`. |
| Plot 2 of the notebook | 91 red boxes. Most have a score near 0.2 and cover the terminal area. This clutter is correct: FCOS returns all scores from 0.2. |
| Plot 3 of the notebook | 7 boxes after `filter` at 0.5: five airplanes and two trucks. The best score is `airplane: 0.75`. |
| `_review/ch10-object-detection/out/montage.png` | 3 images x 3 panels: FCOS all, FCOS at 0.5, YOLOv5s at 0.5. Each large object has one box. |
| `cars.jpeg` | Both detectors find the three cars. FCOS: 0.88, 0.84, 0.73. YOLOv5s: 0.91, 0.89, 0.86. |
| `dog_park.jpeg` | FCOS keeps 15 detections at 0.5, YOLOv5s keeps 11. Both find persons and dogs. |

Things to try in the notebook:

1. Change the threshold in the last cell from 0.5 to 0.3. The count for `airport.jpeg` rises from 7 to 24.
2. Change the threshold to 0.8. No box stays, and torchvision prints a warning.
3. Select `yolo_v5` in the run cell. It returns 7 detections for `airport.jpeg`, no clutter. Its inner limit is 0.25.

The captions use the default font of torchvision. The font is small.
Give `font` (a path to a `.ttf` file) and `font_size` to `draw_bounding_boxes` for larger text.

Speed, measured with `time_models.py` on the CPU (20 threads, image `airport.jpeg`, best of 5 calls):

| Detector | Time for one image | Images per second |
|---|---|---|
| FCOS ResNet-50 FPN | 1293 ms | 0.8 |
| YOLOv5s | 75 ms | 13.3 |

The numbers depend on the load of the machine. Read them as an order of magnitude.
They show the trade-off of Section 10.1.3: the small one-stage YOLO model is much faster.

## Run time

| Run | Time |
|---|---|
| Notebook with `run-one`, first run (downloads 124 MB of FCOS weights) | 34.1 s |
| Notebook with `run-one`, weights in the cache | 9.8 s |
| `check_solution.py` (CPU, both detectors, three images) | 28 s |
| `run_variants.py` (6 notebook runs) | 56 s |

No training. The notebook runs FCOS on the CPU.

## Link to the SO-101 pipeline

`TEACHING.md` step C6 names the use: a success check from a camera on the real arm.
The chapter digest adds a limit: a plain cube is not a COCO class.
Thus these two models need fine-tuning before they can find the cube.
