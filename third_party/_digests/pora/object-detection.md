# Object Detection and Recognition

Source: <https://porabook.com/book/object-detection/>. Book part: perception, chapter 10. Notebook folder: `third_party/pora-exercises/ch10/`.

## Core Idea

Classification states what is in an image. A robot also needs the location of each object.
The chapter covers three tasks: object detection (boxes), semantic segmentation (a class per pixel), instance segmentation (a mask per object).
Keep one mental model: a backbone from chapter 9 gives features. A task head with a multi-task loss gives the output.
Detectors differ in how they propose locations: external proposals, learned anchors, a grid, or learned object queries.
Each step from R-CNN to YOLO and DETR removes one hand-made stage and makes the pipeline end-to-end.
The same paradigms transfer to 3D with seven box parameters and point or voxel features.

## Chapter Map

```mermaid
flowchart TD
    A[Chapter 9: CNN, Transformer, PointNet, voxel features] --> B[10.1.1 R-CNN: selective search, CNN per proposal, SVM]
    B --> C[Fast R-CNN: shared feature map, RoI pooling, multi-task loss]
    C --> D[10.1.2 RPN and Faster R-CNN: anchors, objectness, NMS]
    D --> E[10.1.3 YOLO: one-stage grid regression]
    D --> F[10.1.4 DETR: object queries, set loss, no NMS]
    D --> G[10.2.1 3D boxes, 3D anchors, 3D IoU, BEV IoU]
    G --> H[10.2.3 PointRCNN, VoxelNet: two-stage 3D]
    G --> I[10.2.4 CenterPoint: one-stage 3D]
    F --> J[10.2.5 3DETR]
    D --> K[10.3.2 Mask R-CNN: RoI Align, mask branch]
    L[10.3.1 FCN, U-Net: semantic segmentation] --> K
    K --> M[Panoptic and bottom-up segmentation]
    L --> N[10.3.3 3D segmentation: PointNet++, PointGroup, occupancy, 3D U-Net]
    N --> O[10.3.4 Grasp parts, traversability, affordances]
```

| Section | What it establishes |
|---|---|
| 10.1 2D Object Detection Foundations | The detection output: a set of boxes, classes and confidence scores. |
| 10.1.1 Two-Stage Detection | R-CNN: 2,000 proposals, one CNN pass each. Fast R-CNN: one pass, RoI pooling, joint loss. |
| 10.1.2 Learnable Proposals | The Region Proposal Network (RPN), anchors, objectness, the RPN loss, NMS, Faster R-CNN. |
| 10.1.3 One-Stage Detection: YOLO | Detection as one regression over an $S \times S$ grid. The speed against accuracy trade-off. |
| 10.1.4 Transformer-Based Object Detection | DETR: set prediction with object queries and bipartite matching. |
| 10.2.1 Extending Object Detection to 3D | The 7-parameter box, 3D anchors, 3D and BEV IoU, 3D metrics. |
| 10.2.2 to 10.2.5 3D detectors | PointRCNN, VoxelNet, CenterPoint, 3DETR. |
| 10.3.1 Semantic Segmentation | FCN, transposed convolution, skip connections, U-Net, pixel-wise cross-entropy. |
| 10.3.2 Instance Segmentation | Mask R-CNN with RoI Align. Panoptic segmentation. Bottom-up grouping by embeddings. |
| 10.3.3 3D Segmentation | Point-wise labels, offset-based instances, occupancy grids, 3D U-Net. |
| 10.3.4 Robotics-Specific Applications | Grasp point prediction, terrain traversability, object affordances. |

## Key Results

### Object detection (Definition 10.1)

$$\mathcal{D} = \{(b_i, c_i, s_i)\}_{i=1}^{N}, \qquad b_i = (x_i, y_i, w_i, h_i), \quad c_i \in \mathcal{C} = \{c_1, c_2, \ldots, c_K\}, \quad s_i \in [0, 1]$$

$b_i$ is the bounding box. $c_i$ is the predicted class. $s_i$ is the confidence score.
Use it as the interface of each 2D detector.

### R-CNN

$$s_c(r) = w_c^T \phi(r) + b_c, \qquad \Delta x = w_x^T \phi(r) + b_x, \;\; \Delta y = w_y^T \phi(r) + b_y, \;\; \Delta w = w_w^T \phi(r) + b_w, \;\; \Delta h = w_h^T \phi(r) + b_h$$

$\phi(r)$ is the CNN feature vector of the region proposal $r$. $w_c$, $b_c$ are the SVM parameters of class $c$.

1. Generate about 2,000 region proposals with selective search.
2. Warp each proposal to $227 \times 227$ pixels.
3. Pass each proposal through a pre-trained CNN. The result is a 4096-dimensional feature vector.
4. Classify the features with one SVM per class.
5. Refine the box with linear regressors.

Use it only to understand the two-stage idea. One image takes minutes.

### Fast R-CNN

$$\text{RoI}_{i,j} = \max_{(x', y') \in \text{bin}_{i,j}} F_{x', y'}, \qquad L = L_{\text{cls}}(p, u) + \lambda [u \geq 1] L_{\text{bbox}}(t^u, v), \qquad L_{\text{cls}}(p, u) = -\log p_u$$

$F$ is the shared feature map. $\text{bin}_{i,j}$ is cell $(i, j)$ of a $k \times k$ grid over the proposal, typically $7 \times 7$.
$u$ is the true class, with $u = 0$ for background. $p$ are the class probabilities. $L_{\text{bbox}}$ is the smooth L1 loss.
Use RoI pooling to get a fixed $k \times k \times d$ tensor from a proposal of any size.

### Region Proposal Network

$$x = \Delta x \cdot w_a + x_a, \qquad y = \Delta y \cdot h_a + y_a, \qquad w = w_a \cdot \exp(\Delta w), \qquad h = h_a \cdot \exp(\Delta h)$$

$$L_{\text{RPN}} = \frac{1}{N_{\text{cls}}} \sum_i L_{\text{cls}}(p_i, p_i^*) + \lambda \frac{1}{N_{\text{box}}} \sum_i p_i^* L_{\text{box}}(t_i, t_i^*)$$

$(x_a, y_a, w_a, h_a)$ is an anchor. A feature map of size $H \times W$ gives $H \times W \times k$ proposals.
A common design has 3 scales and 3 aspect ratios, thus $k = 9$.
$p_i^*$ is the objectness label. $L_{\text{cls}}$ is the binary log loss. $L_{\text{box}}$ is the smooth L1 loss.

| Anchor label | Rule |
|---|---|
| Positive | IoU above 0.7 with a ground-truth box, or the highest IoU for a ground-truth box. |
| Negative | IoU below 0.3. |
| Ignored | IoU between the two values. |

### Faster R-CNN and non-maximum suppression

$$L_{\text{total}} = L_{\text{RPN}} + L_{\text{Fast R-CNN}}$$

1. Pass the image through the shared backbone (VGG-16 or ResNet).
2. Generate scored proposals with the RPN.
3. Sort the proposals by objectness score.
4. Remove each proposal that has a high IoU (typically above 0.7) with a higher-scored proposal. This is NMS.
5. Extract RoI features for the top proposals.
6. Classify each proposal and refine its box.

Use it when accuracy matters more than frame rate.

### YOLO

$$\text{output} \in \mathbb{R}^{S \times S \times (B \times 5 + C)}, \qquad \text{Detection Confidence} = P(\text{Class}_i \mid \text{Object}) \times P(\text{Object}) \times \text{IoU}(\text{pred}, \text{truth})$$

$S$ is the grid size. $B$ is the number of boxes per cell. $C$ is the number of classes.
The original YOLO on PASCAL VOC uses $S = 7$, $B = 2$, $C = 20$: a $7 \times 7 \times 30$ tensor.
Each box has $(x, y, w, h, \text{confidence})$. A cell is responsible for an object whose center falls in it.

$$\begin{aligned}
L = \; & \lambda_{\text{coord}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} \left[ (x_i - \hat{x}_i)^2 + (y_i - \hat{y}_i)^2 \right]
+ \lambda_{\text{coord}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} \left[ (w_i - \hat{w}_i)^2 + (h_i - \hat{h}_i)^2 \right] \\
& + \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} (C_i - \hat{C}_i)^2
+ \lambda_{\text{no-obj}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{no-obj}} (C_i - \hat{C}_i)^2
+ \sum_{i=0}^{S^2} \mathbb{1}_{i}^{\text{obj}} \sum_{c \in \text{classes}} (p_i(c) - \hat{p}_i(c))^2
\end{aligned}$$

$\lambda_{\text{coord}} = 5$ and $\lambda_{\text{no-obj}} = 0.5$. $\mathbb{1}_{ij}^{\text{obj}}$ is 1 when box $j$ of cell $i$ is responsible for an object.
The chapter text states a square root on width and height. The formula in the local copy shows no root.
Speed: YOLO 45 FPS, Fast YOLO 155 FPS, Fast R-CNN about 7 FPS.
Use it when the control loop needs detections in real time.

### DETR

1. Compute 2D feature maps with a CNN backbone.
2. Convert the feature maps into a sequence of tokens.
3. Encode the tokens with a Transformer encoder.
4. Relate the encoded tokens to learnable object queries with cross-attention in a Transformer decoder.
5. Predict class, box center and box size for each query with shared fully connected layers.
6. Assign the label "no object" to queries with no true object.
7. Train with a set-based loss: an optimal bipartite matching, then box losses.

Use it to remove region proposals and NMS from the pipeline.

### 3D detection

$$b_i^{3D} = (x, y, z, l, w, h, \theta)$$

$$x = \Delta x \cdot l_a + x_a, \;\; y = \Delta y \cdot w_a + y_a, \;\; z = \Delta z \cdot h_a + z_a, \;\; l = l_a \cdot \exp(\Delta l), \;\; w = w_a \cdot \exp(\Delta w), \;\; h = h_a \cdot \exp(\Delta h), \;\; \theta = \theta_a + \Delta\theta$$

$$\text{IoU}_{3D}(b_1, b_2) = \frac{\text{Volume}(b_1 \cap b_2)}{\text{Volume}(b_1 \cup b_2)}, \qquad \text{IoU}_{BEV}(b_1, b_2) = \frac{\text{Area}(b_1^{BEV} \cap b_2^{BEV})}{\text{Area}(b_1^{BEV} \cup b_2^{BEV})}$$

$(x, y, z)$ is the box center. $(l, w, h)$ are length, width and height. $\theta$ is the orientation.
$b^{BEV}$ is the projection of the box onto the ground plane.
The standard metric is 3D Average Precision at 3D IoU thresholds of 0.5 and 0.7.

| 3D detector | Paradigm | Key mechanism |
|---|---|---|
| PointRCNN | Two-stage, point-based (PointNet++ features). | Foreground point classification, proposals at foreground points, canonical transformation. |
| VoxelNet | Two-stage, voxel-based. | VFE layers, 3D convolutions, 3D anchors, 3D RoI pooling. |
| CenterPoint | One-stage, pillar-based (PointPillars features). | Center heatmap in BEV plus regression maps. Velocity for tracking. |
| 3DETR | Transformer, set prediction. | Object queries, cross-attention, Hungarian matching. No anchors, no NMS. |

$$p_{\text{canonical}} = R^{-1}(p_{\text{local}} - t)$$

$$L_{\text{3D-RPN}} = \frac{1}{N_{\text{cls}}} \sum_i L_{\text{cls}}(p_i, p_i^*) + \lambda \frac{1}{N_{\text{box}}} \sum_i p_i^* L_{\text{3D-box}}(b_i, b_i^*)$$

$$\mathbf{Y}_{\text{heatmap}} = \sigma(\text{Conv}_{2D}(\mathbf{F}_{\text{BEV}})), \quad \mathbf{Y}_{\text{regression}} = \text{Conv}_{2D}(\mathbf{F}_{\text{BEV}}), \quad L_{\text{CenterPoint}} = L_{\text{heatmap}} + \lambda_{\text{reg}} L_{\text{regression}}$$

$$\mathbf{b}_i = \text{MLP}_{\text{box}}(\mathbf{q}_i), \qquad \mathbf{c}_i = \text{MLP}_{\text{class}}(\mathbf{q}_i)$$

$R$ and $t$ are the estimated object rotation and center. $\mathbf{F}_{\text{BEV}}$ is the BEV feature map.
$L_{\text{heatmap}}$ is a focal loss. $L_{\text{regression}}$ is a smooth L1 loss. $\mathbf{q}_i$ is object query $i$ after the decoder.

### Semantic segmentation

$$y_{i,j} = \sum_{m,n} x_{\lfloor i/s \rfloor + m, \lfloor j/s \rfloor + n} \cdot w_{m,n}, \qquad F_{\text{fused}} = \text{Upsample}(F_{\text{deep}}) + F_{\text{shallow}}$$

$$F_{\text{decoder}}^{(i)} = \text{UpConv}(F_{\text{decoder}}^{(i-1)}) \oplus F_{\text{encoder}}^{(i)}, \qquad L_{\text{seg}} = -\frac{1}{HW} \sum_{i=1}^{H} \sum_{j=1}^{W} \sum_{c=1}^{C} y_{i,j,c} \log(\hat{y}_{i,j,c})$$

The first formula is the transposed convolution with stride $s$. $\oplus$ is concatenation.
$y_{i,j,c}$ is the one-hot ground truth. $\hat{y}_{i,j,c}$ is the predicted probability.

| Architecture | Mechanism |
|---|---|
| FCN | $1 \times 1$ convolutions give class score maps at $H/32 \times W/32$. Transposed convolutions upsample. Skip connections add shallow features. |
| U-Net | Symmetric encoder and decoder. Skip connections concatenate encoder features at each scale. |

Class imbalance: use weighted cross-entropy or focal loss.

### Instance segmentation

$$F_{\text{aligned}}(x, y) = \sum_{i,j} I(i, j) \cdot \max(0, 1 - |x - i|) \cdot \max(0, 1 - |y - j|)$$

$$L_{\text{mask}} = -\frac{1}{m^2} \sum_{i,j} \left[ y_{i,j} \log(\hat{y}_{i,j}^{k^*}) + (1 - y_{i,j}) \log(1 - \hat{y}_{i,j}^{k^*}) \right], \qquad d(e_i, e_j) = \| e_i - e_j \|_2$$

RoI Align samples features at exact locations with bilinear interpolation. RoI pooling quantizes them.
$k^*$ is the predicted class. $y_{i,j}$ is the ground-truth mask. $e_i$ is the embedding vector of pixel $i$.

| Method | Mechanism |
|---|---|
| Mask R-CNN (top-down) | Faster R-CNN plus a small FCN mask branch on RoI-aligned features. |
| Panoptic segmentation | Instance masks for "things". Semantic labels for "stuff". |
| Associative embedding (bottom-up) | Pixels of one instance get similar embeddings. Clustering gives the masks. |

### 3D segmentation

$$l_i = \text{MLP}_{\text{seg}}(\mathbf{f}_i^{(L)}), \qquad L_{\text{point-instance}} = L_{\text{semantic}} + \lambda L_{\text{offset}} + \gamma L_{\text{clustering}}$$

$$o_{i,j,k} = \sigma(\text{MLP}(\mathbf{f}_{i,j,k})), \qquad \mathbf{F}_{\text{decoder}}^{(i)} = \text{UpConv3D}(\mathbf{F}_{\text{decoder}}^{(i-1)}) \oplus \mathbf{F}_{\text{encoder}}^{(i)}$$

$\mathbf{f}_i^{(L)}$ is the PointNet++ feature of point $i$. $L_{\text{offset}}$ makes points predict vectors to their instance center (PointGroup).
$o_{i,j,k} \in [0, 1]$ is the occupancy probability of voxel $(i, j, k)$.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| R-CNN | Compute time is free. | 2,000 CNN passes per image. Three separate training stages. |
| Fast R-CNN | External proposals are good and cheap. | Selective search takes seconds per image and cannot learn. |
| Selective search | Fixed heuristics fit the domain. | It cannot adapt to a specific data set or task. |
| RPN anchors | The anchor scales and ratios cover the objects. | Unusual sizes get no positive anchor (Judgment). |
| NMS | Duplicates overlap strongly. Distinct objects do not. | Judgment: it removes true objects that overlap in a dense scene. |
| YOLO grid | At most one object class per cell. | Several small objects in one cell stay undetected. |
| YOLO box predictors | A fixed count of $B$ boxes per cell. | Unusual aspect ratios. Coarse localization from the grid. |
| DETR | A fixed set of object queries is sufficient. | No one-to-one matching exists. Training needs bipartite matching. |
| RoI pooling | Quantized coordinates are accurate enough. | The misalignment degrades masks. Use RoI Align. |
| Pixel-wise cross-entropy | Balanced classes. | Background pixels dominate. Use weighted cross-entropy or focal loss. |
| Bottom-up instance segmentation | The clustering separates the instances. | It needs a robust clustering algorithm. |
| Point-based 3D detection | Geometric precision is the priority. | Higher cost. Two-stage latency. |
| Voxel-based 3D detection | Speed is the priority. | It loses some geometric precision. |
| BEV IoU | Objects sit on a ground plane. | It ignores height differences. |
| 2D detection for manipulation | A box in the image is sufficient. | A grasp needs 3D location, orientation and dimensions. |
| Pre-trained detector | The target classes are in the training set. | Judgment: a plain cube is not a COCO class. Use a promptable model or fine-tune. |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Detection is not in the policy | `SO101PickCubeVision` maps the wrist image to actions end-to-end. ACT and SmolVLA do the same. | Do not put a detector before the policy. Use detection for evaluation and labels only. |
| Detection for success checks | Simulation has `rewards["success"]` with `distance_threshold = 0.05`. The real arm has no such signal. | Judgment: detect the cube in the overhead image at episode end. Compare its position with the target zone. |
| One-stage detector, real time | Overhead camera stream at 30 FPS on the workstation GPU. | Fine-tune a small YOLO on 200 labeled overhead frames, or use a color detector (chapter 8). |
| Confidence score threshold | The success check must not report false successes. | Set the threshold on a held-out set. Report precision and recall of the success label. |
| Instance segmentation | `examples-monorepo` `sam3`: text prompt to masks and boxes, logged to Rerun. | Run `sam3-video-stream` with `--prompt cube` on episode videos. Use the mask centroid as the cube pixel. |
| Mask tracking over an episode | `examples-monorepo` `sam2-streaming`. | Track the cube mask through occlusion by the gripper. A lifted cube moves up in the overhead image. |
| Mask to 3D position | Chapter 6 calibration and chapter 7 triangulation. | Project the mask centroid to the table plane with the overhead homography. Triangulate with the wrist view when the cube leaves the table. |
| Labels for imitation data | LeRobot episodes from `physical-ai-studio`. `trossen-oss` queries episodes by a quality metric. | Store a success flag and the cube track per episode. Train ACT only on successful episodes. |
| Reward checks in simulation | `playground_view.sh MODE=record` writes wrist camera recordings. | Run the same detector on simulated and real frames. A score gap measures the camera appearance gap (Judgment). |
| 3D detection with 7-parameter boxes | Not used directly. No lidar or depth input exists. | Useful with a later depth camera: cube pose as $(x, y, z, l, w, h, \theta)$ for a scripted grasp baseline. |
| Open-vocabulary 3D segmentation | `VLSplat`: SAM3 masks lifted to 3D Gaussian groups, one 3D box and class per node. | Offline only. Edit `TEXT_PROMPTS` and `target_classes` for tabletop objects. Use the map for scene layout, not for control. |
| Semantic segmentation, U-Net | `examples-monorepo` `monoprior` depth models use the same dense encoder-decoder idea. | No own training is necessary. |
| Part segmentation for grasps | Not used directly. The cube has no parts. | Useful for the later VLA tasks with handles and tools. |
| Occupancy grids, traversability | Not used directly. | Useful for mobile robots and for Isaac ROS Nvblox with a depth camera. |
| Detector acceleration | `examples-monorepo` `trtkit`. | Export the detector to ONNX. Build a TensorRT engine if the success check must run online. |

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `ch10/exercises/object_detection.ipynb` | `fcos_resnet50` and `yolo_v5`: load and evaluate a pre-trained detector. `draw_result`: overlay boxes, labels and scores. `filter`: apply a score threshold. | 1 |
| `ch10/exercises/yolov5s.pt` | YOLOv5 small weights for the notebook. | Data |
| `ch10/exercises/images/airport.jpeg`, `cars.jpeg`, `dog_park.jpeg` | Three test images. | Data |
| Own frames (Judgment) | Run both detectors on an overhead frame of the SO-101 table. Note what they miss. | 2 |

The notebook calls `torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)`. This needs internet on first use.
The FCOS weights also download on first use. Run the notebook on a login node once.

Self-check questions:

| Question | Answer from the chapter |
|---|---|
| What did Fast R-CNN change against R-CNN? | One CNN pass per image, RoI pooling on the shared feature map, one multi-task loss. |
| What does the RPN predict at each position? | An objectness score and box refinements for $k$ anchors. |
| Why is YOLO weak on small objects? | Several small objects in one grid cell cannot be detected independently. |
| Which two hand-made components does DETR remove? | Region proposals and non-maximum suppression. |
| Why does Mask R-CNN use RoI Align? | RoI pooling quantizes coordinates. The misalignment degrades the masks. |

## Further Reading

| Reference | Why the chapter recommends it |
|---|---|
| Seminal two-stage detection paper (Faster R-CNN line) | Foundation of proposal-based detection. |
| Seminal one-stage detection paper (YOLO) | Foundation of real-time detection. |
| Carion et al. (2020), DETR | The set prediction paradigm. |
| Shi et al., PointRCNN | Point-based 3D detection. |
| Zhou and Tuzel (2018), VoxelNet | Voxel-based 3D detection. |
| He et al. (2017), Mask R-CNN | Instance segmentation. |
| Ronneberger et al. (2015), U-Net | Semantic segmentation. |
