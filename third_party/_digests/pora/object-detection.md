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
| 10.1.3 One-Stage Detection: YOLO | Detection as one regression over an $`S \times S`$ grid. The speed against accuracy trade-off. |
| 10.1.4 Transformer-Based Object Detection | DETR: set prediction with object queries and bipartite matching. |
| 10.2.1 Extending Object Detection to 3D | The 7-parameter box, 3D anchors, 3D and BEV IoU, 3D metrics. |
| 10.2.2 to 10.2.5 3D detectors | PointRCNN, VoxelNet, CenterPoint, 3DETR. |
| 10.3.1 Semantic Segmentation | FCN, transposed convolution, skip connections, U-Net, pixel-wise cross-entropy. |
| 10.3.2 Instance Segmentation | Mask R-CNN with RoI Align. Panoptic segmentation. Bottom-up grouping by embeddings. |
| 10.3.3 3D Segmentation | Point-wise labels, offset-based instances, occupancy grids, 3D U-Net. |
| 10.3.4 Robotics-Specific Applications | Grasp point prediction, terrain traversability, object affordances. |

## Key Results

### Object detection (Definition 10.1)

A detector returns a set of detections, one for each object that it finds. The box tells the robot where the object is.

```math
\mathcal{D} = \{(\textcolor{#3078db}{b_i}, \textcolor{#3078db}{c_i}, \textcolor{#c05192}{s_i})\}_{i=1}^{N}, \qquad b_i = (x_i, y_i, w_i, h_i), \quad c_i \in \textcolor{#7d6cc4}{\mathcal{C}} = \{c_1, c_2, \ldots, c_K\}, \quad s_i \in [0, 1]
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{b_i} &\quad \textcolor{#3078db}{\textbf{box}\text{: position and size of object }i}
\\ \textcolor{#3078db}{c_i} &\quad \textcolor{#3078db}{\textbf{class}\text{: what object }i\text{ is}}
\\ \textcolor{#c05192}{s_i} &\quad \textcolor{#c05192}{\textbf{confidence score}\text{: how sure the detector is}}
\\ \textcolor{#7d6cc4}{\mathcal{C}} &\quad \textcolor{#7d6cc4}{\textbf{class set}\text{: the }K\text{ classes that the detector knows}}
\end{aligned}
```

$`b_i`$ is the bounding box. $`c_i`$ is the predicted class. $`s_i`$ is the confidence score.
Use it as the interface of each 2D detector.

### R-CNN

R-CNN scores each region proposal with one linear SVM for each class. Linear regressors on the same features correct the box.

```math
s_c(r) = \textcolor{#3078db}{w_c}^T \textcolor{#168874}{\phi(r)} + \textcolor{#3078db}{b_c}, \qquad \textcolor{#3078db}{\Delta x} = w_x^T \textcolor{#168874}{\phi(r)} + b_x, \;\; \textcolor{#3078db}{\Delta y} = w_y^T \textcolor{#168874}{\phi(r)} + b_y, \;\; \textcolor{#3078db}{\Delta w} = w_w^T \textcolor{#168874}{\phi(r)} + b_w, \;\; \textcolor{#3078db}{\Delta h} = w_h^T \textcolor{#168874}{\phi(r)} + b_h
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{w_c, b_c} &\quad \textcolor{#3078db}{\textbf{SVM parameters}\text{: learned weights and bias of class }c}
\\ \textcolor{#168874}{\phi(r)} &\quad \textcolor{#168874}{\textbf{CNN features}\text{: 4096 numbers that describe proposal }r}
\\ \textcolor{#3078db}{\Delta x, \Delta y, \Delta w, \Delta h} &\quad \textcolor{#3078db}{\textbf{box corrections}\text{: shift and resize the proposal box}}
\end{aligned}
```

$`\phi(r)`$ is the CNN feature vector of the region proposal $`r`$. $`w_c`$, $`b_c`$ are the SVM parameters of class $`c`$.

1. Generate about 2,000 region proposals with selective search.
2. Warp each proposal to $`227 \times 227`$ pixels.
3. Pass each proposal through a pre-trained CNN. The result is a 4096-dimensional feature vector.
4. Classify the features with one SVM per class.
5. Refine the box with linear regressors.

Use it only to understand the two-stage idea. One image takes minutes.

### Fast R-CNN

Fast R-CNN runs the CNN once for each image. RoI pooling takes the maximum feature in each grid cell of a proposal. One loss trains the class and the box together.

```math
\text{RoI}_{i,j} = \max_{(x', y') \in \textcolor{#7d6cc4}{\text{bin}_{i,j}}} \textcolor{#168874}{F_{x', y'}}, \qquad L = \textcolor{#bd601c}{L_{\text{cls}}(p, u)} + \textcolor{#c05192}{\lambda} \textcolor{#168874}{[u \geq 1]} \textcolor{#bd601c}{L_{\text{bbox}}(t^u, v)}, \qquad L_{\text{cls}}(p, u) = -\log p_u
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\text{bin}_{i,j}} &\quad \textcolor{#7d6cc4}{\textbf{grid cell}\text{: cell }(i, j)\text{ of the }k \times k\text{ grid}}
\\ \textcolor{#168874}{F_{x', y'}} &\quad \textcolor{#168874}{\textbf{shared feature map}\text{: computed once for the whole image}}
\\ \textcolor{#bd601c}{L_{\text{cls}}(p, u)} &\quad \textcolor{#bd601c}{\textbf{class loss}\text{: low when the true class gets high probability}}
\\ \textcolor{#c05192}{\lambda} &\quad \textcolor{#c05192}{\textbf{balance weight}\text{: trades the box loss against the class loss}}
\\ \textcolor{#168874}{[u \geq 1]} &\quad \textcolor{#168874}{\textbf{object indicator}\text{: 1 for an object, 0 for background}}
\\ \textcolor{#bd601c}{L_{\text{bbox}}(t^u, v)} &\quad \textcolor{#bd601c}{\textbf{box loss}\text{: smooth L1 error of the box offsets}}
\end{aligned}
```

$`F`$ is the shared feature map. $`\text{bin}_{i,j}`$ is cell $`(i, j)`$ of a $`k \times k`$ grid over the proposal, typically $`7 \times 7`$.
$`u`$ is the true class, with $`u = 0`$ for background. $`p`$ are the class probabilities. $`L_{\text{bbox}}`$ is the smooth L1 loss.
Use RoI pooling to get a fixed $`k \times k \times d`$ tensor from a proposal of any size.

### Region Proposal Network

The RPN turns each anchor into a proposal box. Predicted offsets shift the anchor center and scale its width and height.

```math
x = \textcolor{#3078db}{\Delta x} \cdot \textcolor{#7d6cc4}{w_a} + \textcolor{#7d6cc4}{x_a}, \qquad y = \textcolor{#3078db}{\Delta y} \cdot \textcolor{#7d6cc4}{h_a} + \textcolor{#7d6cc4}{y_a}, \qquad w = \textcolor{#7d6cc4}{w_a} \cdot \textcolor{#3078db}{\exp(\Delta w)}, \qquad h = \textcolor{#7d6cc4}{h_a} \cdot \textcolor{#3078db}{\exp(\Delta h)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\Delta x, \Delta y} &\quad \textcolor{#3078db}{\textbf{center offsets}\text{: shift in units of the anchor size}}
\\ \textcolor{#7d6cc4}{w_a, h_a} &\quad \textcolor{#7d6cc4}{\textbf{anchor size}\text{: width and height of the template box}}
\\ \textcolor{#7d6cc4}{x_a, y_a} &\quad \textcolor{#7d6cc4}{\textbf{anchor center}\text{: position of the template box}}
\\ \textcolor{#3078db}{\exp(\Delta w), \exp(\Delta h)} &\quad \textcolor{#3078db}{\textbf{scale factors}\text{: always positive, so the size stays positive}}
\end{aligned}
```

One loss trains the objectness scores and the box offsets of the anchors. The box term counts only for positive anchors.

```math
L_{\text{RPN}} = \textcolor{#7d6cc4}{\frac{1}{N_{\text{cls}}}} \sum_i \textcolor{#bd601c}{L_{\text{cls}}(p_i, p_i^*)} + \textcolor{#c05192}{\lambda} \textcolor{#7d6cc4}{\frac{1}{N_{\text{box}}}} \sum_i \textcolor{#168874}{p_i^*} \textcolor{#bd601c}{L_{\text{box}}(t_i, t_i^*)}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{1}{N_{\text{cls}}}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: averages the objectness loss}}
\\ \textcolor{#bd601c}{L_{\text{cls}}(p_i, p_i^*)} &\quad \textcolor{#bd601c}{\textbf{objectness loss}\text{: binary log loss of anchor }i}
\\ \textcolor{#c05192}{\lambda} &\quad \textcolor{#c05192}{\textbf{balance weight}\text{: trades the box loss against objectness}}
\\ \textcolor{#7d6cc4}{\tfrac{1}{N_{\text{box}}}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: averages the box loss}}
\\ \textcolor{#168874}{p_i^*} &\quad \textcolor{#168874}{\textbf{objectness label}\text{: 1 for a positive anchor, else 0}}
\\ \textcolor{#bd601c}{L_{\text{box}}(t_i, t_i^*)} &\quad \textcolor{#bd601c}{\textbf{box loss}\text{: smooth L1 error of the box offsets}}
\end{aligned}
```

$`(x_a, y_a, w_a, h_a)`$ is an anchor. A feature map of size $`H \times W`$ gives $`H \times W \times k`$ proposals.
A common design has 3 scales and 3 aspect ratios, thus $`k = 9`$.
$`p_i^*`$ is the objectness label. $`L_{\text{cls}}`$ is the binary log loss. $`L_{\text{box}}`$ is the smooth L1 loss.

| Anchor label | Rule |
|---|---|
| Positive | IoU above 0.7 with a ground-truth box, or the highest IoU for a ground-truth box. |
| Negative | IoU below 0.3. |
| Ignored | IoU between the two values. |

### Faster R-CNN and non-maximum suppression

Faster R-CNN trains the RPN and the Fast R-CNN head together. The total loss is the sum of the two losses.

```math
L_{\text{total}} = \textcolor{#bd601c}{L_{\text{RPN}}} + \textcolor{#bd601c}{L_{\text{Fast R-CNN}}}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{L_{\text{RPN}}} &\quad \textcolor{#bd601c}{\textbf{proposal loss}\text{: objectness and anchor offsets}}
\\ \textcolor{#bd601c}{L_{\text{Fast R-CNN}}} &\quad \textcolor{#bd601c}{\textbf{detection loss}\text{: class and box of each proposal}}
\end{aligned}
```

1. Pass the image through the shared backbone (VGG-16 or ResNet).
2. Generate scored proposals with the RPN.
3. Sort the proposals by objectness score.
4. Remove each proposal that has a high IoU (typically above 0.7) with a higher-scored proposal. This is NMS.
5. Extract RoI features for the top proposals.
6. Classify each proposal and refine its box.

Use it when accuracy matters more than frame rate.

### YOLO

YOLO predicts all boxes in one pass, as one tensor over a grid of cells. The detection confidence of a box combines class, objectness and box quality.

```math
\text{output} \in \mathbb{R}^{\textcolor{#7d6cc4}{S} \times \textcolor{#7d6cc4}{S} \times (\textcolor{#7d6cc4}{B} \times 5 + \textcolor{#7d6cc4}{C})}, \qquad \text{Detection Confidence} = \textcolor{#c05192}{P(\text{Class}_i \mid \text{Object})} \times \textcolor{#c05192}{P(\text{Object})} \times \textcolor{#c05192}{\text{IoU}(\text{pred}, \text{truth})}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{S} &\quad \textcolor{#7d6cc4}{\textbf{grid size}\text{: the image splits into }S \times S\text{ cells}}
\\ \textcolor{#7d6cc4}{B} &\quad \textcolor{#7d6cc4}{\textbf{boxes per cell}\text{: each box adds 5 numbers}}
\\ \textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{number of classes}\text{: each cell holds one probability per class}}
\\ \textcolor{#c05192}{P(\text{Class}_i \mid \text{Object})} &\quad \textcolor{#c05192}{\textbf{class probability}\text{: class }i\text{, if the cell holds an object}}
\\ \textcolor{#c05192}{P(\text{Object})} &\quad \textcolor{#c05192}{\textbf{objectness}\text{: probability that the box holds an object}}
\\ \textcolor{#c05192}{\text{IoU}(\text{pred}, \text{truth})} &\quad \textcolor{#c05192}{\textbf{box quality}\text{: overlap of the predicted and the true box}}
\end{aligned}
```

$`S`$ is the grid size. $`B`$ is the number of boxes per cell. $`C`$ is the number of classes.
The original YOLO on PASCAL VOC uses $`S = 7`$, $`B = 2`$, $`C = 20`$: a $`7 \times 7 \times 30`$ tensor.
Each box has $`(x, y, w, h, \text{confidence})`$. A cell is responsible for an object whose center falls in it.

The YOLO loss adds the squared errors of box, confidence and class. Two weights set the balance between these terms.

```math
\begin{aligned}
L = \; & \textcolor{#c05192}{\lambda_{\text{coord}}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} \textcolor{#bd601c}{\left[ (x_i - \hat{x}_i)^2 + (y_i - \hat{y}_i)^2 \right]}
+ \textcolor{#c05192}{\lambda_{\text{coord}}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} \textcolor{#bd601c}{\left[ (w_i - \hat{w}_i)^2 + (h_i - \hat{h}_i)^2 \right]}
\\ & + \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} \textcolor{#bd601c}{(C_i - \hat{C}_i)^2}
+ \textcolor{#c05192}{\lambda_{\text{no-obj}}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{no-obj}} \textcolor{#bd601c}{(C_i - \hat{C}_i)^2}
+ \sum_{i=0}^{S^2} \mathbb{1}_{i}^{\text{obj}} \sum_{c \in \text{classes}} \textcolor{#bd601c}{(p_i(c) - \hat{p}_i(c))^2}
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\lambda_{\text{coord}}} &\quad \textcolor{#c05192}{\textbf{coordinate weight}\text{: 5, so box errors count more}}
\\ \textcolor{#bd601c}{\left[ (x_i - \hat{x}_i)^2 + (y_i - \hat{y}_i)^2 \right]} &\quad \textcolor{#bd601c}{\textbf{center error}\text{: squared error of the box center}}
\\ \textcolor{#bd601c}{\left[ (w_i - \hat{w}_i)^2 + (h_i - \hat{h}_i)^2 \right]} &\quad \textcolor{#bd601c}{\textbf{size error}\text{: squared error of width and height}}
\\ \textcolor{#bd601c}{(C_i - \hat{C}_i)^2} &\quad \textcolor{#bd601c}{\textbf{confidence error}\text{: squared error of the box confidence}}
\\ \textcolor{#c05192}{\lambda_{\text{no-obj}}} &\quad \textcolor{#c05192}{\textbf{no-object weight}\text{: 0.5, so boxes without objects count less}}
\\ \textcolor{#bd601c}{(p_i(c) - \hat{p}_i(c))^2} &\quad \textcolor{#bd601c}{\textbf{class error}\text{: squared error of each class probability}}
\end{aligned}
```

$`\lambda_{\text{coord}} = 5`$ and $`\lambda_{\text{no-obj}} = 0.5`$. $`\mathbb{1}_{ij}^{\text{obj}}`$ is 1 when box $`j`$ of cell $`i`$ is responsible for an object.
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

A 3D box has seven parameters: center, size and orientation. A grasp needs all seven, not only a box in the image.

```math
b_i^{3D} = (\textcolor{#3078db}{x, y, z}, \textcolor{#3078db}{l, w, h}, \textcolor{#3078db}{\theta})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{x, y, z} &\quad \textcolor{#3078db}{\textbf{center}\text{: position of the box in 3D}}
\\ \textcolor{#3078db}{l, w, h} &\quad \textcolor{#3078db}{\textbf{size}\text{: length, width and height}}
\\ \textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{orientation}\text{: rotation about the vertical axis}}
\end{aligned}
```

The network refines 3D anchors like 2D anchors, with seven offsets instead of four. The angle gets an additive correction.

```math
x = \textcolor{#3078db}{\Delta x} \cdot \textcolor{#7d6cc4}{l_a} + \textcolor{#7d6cc4}{x_a}, \;\; y = \textcolor{#3078db}{\Delta y} \cdot \textcolor{#7d6cc4}{w_a} + \textcolor{#7d6cc4}{y_a}, \;\; z = \textcolor{#3078db}{\Delta z} \cdot \textcolor{#7d6cc4}{h_a} + \textcolor{#7d6cc4}{z_a}, \;\; l = \textcolor{#7d6cc4}{l_a} \cdot \textcolor{#3078db}{\exp(\Delta l)}, \;\; w = \textcolor{#7d6cc4}{w_a} \cdot \textcolor{#3078db}{\exp(\Delta w)}, \;\; h = \textcolor{#7d6cc4}{h_a} \cdot \textcolor{#3078db}{\exp(\Delta h)}, \;\; \theta = \textcolor{#7d6cc4}{\theta_a} + \textcolor{#3078db}{\Delta\theta}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\Delta x, \Delta y, \Delta z} &\quad \textcolor{#3078db}{\textbf{center offsets}\text{: shift in units of the anchor size}}
\\ \textcolor{#7d6cc4}{l_a, w_a, h_a} &\quad \textcolor{#7d6cc4}{\textbf{anchor size}\text{: length, width and height of the template}}
\\ \textcolor{#7d6cc4}{x_a, y_a, z_a} &\quad \textcolor{#7d6cc4}{\textbf{anchor center}\text{: position of the template box}}
\\ \textcolor{#3078db}{\exp(\Delta l), \exp(\Delta w), \exp(\Delta h)} &\quad \textcolor{#3078db}{\textbf{scale factors}\text{: always positive, so the size stays positive}}
\\ \textcolor{#7d6cc4}{\theta_a} &\quad \textcolor{#7d6cc4}{\textbf{anchor orientation}\text{: fixed angle of the template}}
\\ \textcolor{#3078db}{\Delta\theta} &\quad \textcolor{#3078db}{\textbf{angle correction}\text{: added to the anchor angle}}
\end{aligned}
```

IoU measures how much two boxes overlap: 0 for no overlap, 1 for the same box. BEV IoU compares only the footprints on the ground plane. 3D NMS and the 3D metrics use them.

```math
\text{IoU}_{3D}(b_1, b_2) = \frac{\textcolor{#3078db}{\text{Volume}(b_1 \cap b_2)}}{\textcolor{#7d6cc4}{\text{Volume}(b_1 \cup b_2)}}, \qquad \text{IoU}_{BEV}(b_1, b_2) = \frac{\textcolor{#3078db}{\text{Area}(b_1^{BEV} \cap b_2^{BEV})}}{\textcolor{#7d6cc4}{\text{Area}(b_1^{BEV} \cup b_2^{BEV})}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\text{Volume}(b_1 \cap b_2)} &\quad \textcolor{#3078db}{\textbf{overlap}\text{: volume inside both boxes}}
\\ \textcolor{#7d6cc4}{\text{Volume}(b_1 \cup b_2)} &\quad \textcolor{#7d6cc4}{\textbf{union}\text{: volume inside either box, scales IoU to }[0, 1]}
\\ \textcolor{#3078db}{\text{Area}(b_1^{BEV} \cap b_2^{BEV})} &\quad \textcolor{#3078db}{\textbf{footprint overlap}\text{: shared area on the ground plane}}
\\ \textcolor{#7d6cc4}{\text{Area}(b_1^{BEV} \cup b_2^{BEV})} &\quad \textcolor{#7d6cc4}{\textbf{footprint union}\text{: area inside either footprint}}
\end{aligned}
```

$`(x, y, z)`$ is the box center. $`(l, w, h)`$ are length, width and height. $`\theta`$ is the orientation.
$`b^{BEV}`$ is the projection of the box onto the ground plane.
The standard metric is 3D Average Precision at 3D IoU thresholds of 0.5 and 0.7.

| 3D detector | Paradigm | Key mechanism |
|---|---|---|
| PointRCNN | Two-stage, point-based (PointNet++ features). | Foreground point classification, proposals at foreground points, canonical transformation. |
| VoxelNet | Two-stage, voxel-based. | VFE layers, 3D convolutions, 3D anchors, 3D RoI pooling. |
| CenterPoint | One-stage, pillar-based (PointPillars features). | Center heatmap in BEV plus regression maps. Velocity for tracking. |
| 3DETR | Transformer, set prediction. | Object queries, cross-attention, Hungarian matching. No anchors, no NMS. |

PointRCNN moves the points of each proposal into the frame of the object. Then the second stage sees each object in the same pose.

```math
p_{\text{canonical}} = \textcolor{#3078db}{R}^{-1}(\textcolor{#168874}{p_{\text{local}}} - \textcolor{#3078db}{t})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{R} &\quad \textcolor{#3078db}{\textbf{object rotation}\text{: estimated; the inverse undoes it}}
\\ \textcolor{#168874}{p_{\text{local}}} &\quad \textcolor{#168874}{\textbf{point}\text{: a measured point inside the proposal}}
\\ \textcolor{#3078db}{t} &\quad \textcolor{#3078db}{\textbf{object center}\text{: estimated; subtracting it centers the points}}
\end{aligned}
```

VoxelNet trains its 3D RPN with the RPN loss of 2D detection. Only the box term changes: it covers all seven box parameters.

```math
L_{\text{3D-RPN}} = \frac{1}{N_{\text{cls}}} \sum_i \textcolor{#bd601c}{L_{\text{cls}}(p_i, p_i^*)} + \textcolor{#c05192}{\lambda} \frac{1}{N_{\text{box}}} \sum_i \textcolor{#168874}{p_i^*} \textcolor{#bd601c}{L_{\text{3D-box}}(b_i, b_i^*)}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{L_{\text{cls}}(p_i, p_i^*)} &\quad \textcolor{#bd601c}{\textbf{objectness loss}\text{: binary log loss of anchor }i}
\\ \textcolor{#c05192}{\lambda} &\quad \textcolor{#c05192}{\textbf{balance weight}\text{: trades the box loss against objectness}}
\\ \textcolor{#168874}{p_i^*} &\quad \textcolor{#168874}{\textbf{objectness label}\text{: 1 for a positive anchor, else 0}}
\\ \textcolor{#bd601c}{L_{\text{3D-box}}(b_i, b_i^*)} &\quad \textcolor{#bd601c}{\textbf{3D box loss}\text{: error over all seven box parameters}}
\end{aligned}
```

CenterPoint finds object centers as peaks of a heatmap in bird's-eye view. Regression maps give the box parameters at each peak.

```math
\mathbf{Y}_{\text{heatmap}} = \textcolor{#7d6cc4}{\sigma}(\text{Conv}_{2D}(\textcolor{#168874}{\mathbf{F}_{\text{BEV}}})), \quad \mathbf{Y}_{\text{regression}} = \text{Conv}_{2D}(\textcolor{#168874}{\mathbf{F}_{\text{BEV}}}), \quad L_{\text{CenterPoint}} = \textcolor{#bd601c}{L_{\text{heatmap}}} + \textcolor{#c05192}{\lambda_{\text{reg}}} \textcolor{#bd601c}{L_{\text{regression}}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\sigma} &\quad \textcolor{#7d6cc4}{\textbf{sigmoid}\text{: turns each score into a center probability}}
\\ \textcolor{#168874}{\mathbf{F}_{\text{BEV}}} &\quad \textcolor{#168874}{\textbf{BEV feature map}\text{: pillar features seen from above}}
\\ \textcolor{#bd601c}{L_{\text{heatmap}}} &\quad \textcolor{#bd601c}{\textbf{heatmap loss}\text{: focal loss, because most cells are background}}
\\ \textcolor{#c05192}{\lambda_{\text{reg}}} &\quad \textcolor{#c05192}{\textbf{balance weight}\text{: scales the regression loss}}
\\ \textcolor{#bd601c}{L_{\text{regression}}} &\quad \textcolor{#bd601c}{\textbf{regression loss}\text{: smooth L1 error of the box parameters}}
\end{aligned}
```

3DETR turns each object query into one box and one class. It needs no anchors and no NMS.

```math
\textcolor{#3078db}{\mathbf{b}_i} = \text{MLP}_{\text{box}}(\textcolor{#168874}{\mathbf{q}_i}), \qquad \textcolor{#3078db}{\mathbf{c}_i} = \text{MLP}_{\text{class}}(\textcolor{#168874}{\mathbf{q}_i})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mathbf{b}_i} &\quad \textcolor{#3078db}{\textbf{box}\text{: 3D box parameters from query }i}
\\ \textcolor{#168874}{\mathbf{q}_i} &\quad \textcolor{#168874}{\textbf{object query}\text{: learned query after cross-attention to the scene}}
\\ \textcolor{#3078db}{\mathbf{c}_i} &\quad \textcolor{#3078db}{\textbf{class}\text{: class prediction from query }i}
\end{aligned}
```

$`R`$ and $`t`$ are the estimated object rotation and center. $`\mathbf{F}_{\text{BEV}}`$ is the BEV feature map.
$`L_{\text{heatmap}}`$ is a focal loss. $`L_{\text{regression}}`$ is a smooth L1 loss. $`\mathbf{q}_i`$ is object query $`i`$ after the decoder.

### Semantic segmentation

FCN upsamples coarse class maps with a learned transposed convolution. A skip connection adds sharp features of a shallow layer.

```math
y_{i,j} = \sum_{m,n} \textcolor{#168874}{x}_{\lfloor i/\textcolor{#7d6cc4}{s} \rfloor + m, \lfloor j/\textcolor{#7d6cc4}{s} \rfloor + n} \cdot \textcolor{#3078db}{w_{m,n}}, \qquad F_{\text{fused}} = \text{Upsample}(\textcolor{#168874}{F_{\text{deep}}}) + \textcolor{#168874}{F_{\text{shallow}}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{x} &\quad \textcolor{#168874}{\textbf{coarse input}\text{: low-resolution input map}}
\\ \textcolor{#7d6cc4}{s} &\quad \textcolor{#7d6cc4}{\textbf{stride}\text{: the output is }s\text{ times larger}}
\\ \textcolor{#3078db}{w_{m,n}} &\quad \textcolor{#3078db}{\textbf{kernel}\text{: learned weights of the transposed convolution}}
\\ \textcolor{#168874}{F_{\text{deep}}} &\quad \textcolor{#168874}{\textbf{deep features}\text{: coarse, but rich in meaning}}
\\ \textcolor{#168874}{F_{\text{shallow}}} &\quad \textcolor{#168874}{\textbf{shallow features}\text{: fine detail from an early layer}}
\end{aligned}
```

U-Net joins the encoder features of the same scale to each decoder level. The loss is the mean cross-entropy over all pixels.

```math
F_{\text{decoder}}^{(i)} = \text{UpConv}(\textcolor{#168874}{F_{\text{decoder}}^{(i-1)}}) \oplus \textcolor{#168874}{F_{\text{encoder}}^{(i)}}, \qquad L_{\text{seg}} = -\textcolor{#7d6cc4}{\frac{1}{HW}} \sum_{i=1}^{H} \sum_{j=1}^{W} \sum_{c=1}^{C} \textcolor{#168874}{y_{i,j,c}} \log(\textcolor{#c05192}{\hat{y}_{i,j,c}})
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{F_{\text{decoder}}^{(i-1)}} &\quad \textcolor{#168874}{\textbf{decoder features}\text{: output of the coarser level}}
\\ \textcolor{#168874}{F_{\text{encoder}}^{(i)}} &\quad \textcolor{#168874}{\textbf{skip features}\text{: encoder output at the same scale}}
\\ \textcolor{#7d6cc4}{\tfrac{1}{HW}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: mean over all }H \times W\text{ pixels}}
\\ \textcolor{#168874}{y_{i,j,c}} &\quad \textcolor{#168874}{\textbf{ground truth}\text{: 1 for the true class of the pixel}}
\\ \textcolor{#c05192}{\hat{y}_{i,j,c}} &\quad \textcolor{#c05192}{\textbf{predicted probability}\text{: of class }c\text{ at pixel }(i, j)}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/08_entropy_kl.py`](../../../interactive_math/foundations/08_entropy_kl.py).

The first formula is the transposed convolution with stride $`s`$. $`\oplus`$ is concatenation.
$`y_{i,j,c}`$ is the one-hot ground truth. $`\hat{y}_{i,j,c}`$ is the predicted probability.

| Architecture | Mechanism |
|---|---|
| FCN | $`1 \times 1`$ convolutions give class score maps at $`H/32 \times W/32`$. Transposed convolutions upsample. Skip connections add shallow features. |
| U-Net | Symmetric encoder and decoder. Skip connections concatenate encoder features at each scale. |

Class imbalance: use weighted cross-entropy or focal loss.

### Instance segmentation

Mask R-CNN needs exact features for its masks. RoI Align mixes the four nearest grid values with bilinear weights.

```math
F_{\text{aligned}}(\textcolor{#3078db}{x, y}) = \sum_{i,j} \textcolor{#168874}{I(i, j)} \cdot \textcolor{#c05192}{\max(0, 1 - |x - i|)} \cdot \textcolor{#c05192}{\max(0, 1 - |y - j|)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{x, y} &\quad \textcolor{#3078db}{\textbf{sample point}\text{: exact position, not rounded to the grid}}
\\ \textcolor{#168874}{I(i, j)} &\quad \textcolor{#168874}{\textbf{feature value}\text{: feature map at grid point }(i, j)}
\\ \textcolor{#c05192}{\max(0, 1 - |x - i|)} &\quad \textcolor{#c05192}{\textbf{bilinear weight}\text{: falls to 0 one cell away in }x}
\\ \textcolor{#c05192}{\max(0, 1 - |y - j|)} &\quad \textcolor{#c05192}{\textbf{bilinear weight}\text{: the same along }y}
\end{aligned}
```

The mask loss is a binary cross-entropy for each mask pixel, only for the predicted class. Bottom-up methods group pixels whose embeddings lie close together.

```math
L_{\text{mask}} = -\textcolor{#7d6cc4}{\frac{1}{m^2}} \sum_{i,j} \left[ \textcolor{#168874}{y_{i,j}} \log(\textcolor{#c05192}{\hat{y}_{i,j}^{k^*}}) + (1 - \textcolor{#168874}{y_{i,j}}) \log(1 - \textcolor{#c05192}{\hat{y}_{i,j}^{k^*}}) \right], \qquad d(e_i, e_j) = \| \textcolor{#168874}{e_i} - \textcolor{#168874}{e_j} \|_2
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{1}{m^2}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: mean over the }m \times m\text{ mask pixels}}
\\ \textcolor{#168874}{y_{i,j}} &\quad \textcolor{#168874}{\textbf{true mask}\text{: 1 inside the object, else 0}}
\\ \textcolor{#c05192}{\hat{y}_{i,j}^{k^*}} &\quad \textcolor{#c05192}{\textbf{mask probability}\text{: predicted for class }k^*\text{ only}}
\\ \textcolor{#168874}{e_i, e_j} &\quad \textcolor{#168874}{\textbf{pixel embeddings}\text{: close for pixels of one instance}}
\end{aligned}
```

RoI Align samples features at exact locations with bilinear interpolation. RoI pooling quantizes them.
$`k^*`$ is the predicted class. $`y_{i,j}`$ is the ground-truth mask. $`e_i`$ is the embedding vector of pixel $`i`$.

| Method | Mechanism |
|---|---|
| Mask R-CNN (top-down) | Faster R-CNN plus a small FCN mask branch on RoI-aligned features. |
| Panoptic segmentation | Instance masks for "things". Semantic labels for "stuff". |
| Associative embedding (bottom-up) | Pixels of one instance get similar embeddings. Clustering gives the masks. |

### 3D segmentation

A shared MLP labels each point from its PointNet++ feature. PointGroup adds offset and clustering terms to separate the instances.

```math
l_i = \text{MLP}_{\text{seg}}(\textcolor{#168874}{\mathbf{f}_i^{(L)}}), \qquad L_{\text{point-instance}} = \textcolor{#bd601c}{L_{\text{semantic}}} + \textcolor{#c05192}{\lambda} \textcolor{#bd601c}{L_{\text{offset}}} + \textcolor{#c05192}{\gamma} \textcolor{#bd601c}{L_{\text{clustering}}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\mathbf{f}_i^{(L)}} &\quad \textcolor{#168874}{\textbf{point feature}\text{: PointNet++ feature of point }i\text{ after }L\text{ layers}}
\\ \textcolor{#bd601c}{L_{\text{semantic}}} &\quad \textcolor{#bd601c}{\textbf{semantic loss}\text{: class error of each point}}
\\ \textcolor{#c05192}{\lambda} &\quad \textcolor{#c05192}{\textbf{offset weight}\text{: scales the offset loss}}
\\ \textcolor{#bd601c}{L_{\text{offset}}} &\quad \textcolor{#bd601c}{\textbf{offset loss}\text{: error of the vectors to the instance center}}
\\ \textcolor{#c05192}{\gamma} &\quad \textcolor{#c05192}{\textbf{clustering weight}\text{: scales the clustering loss}}
\\ \textcolor{#bd601c}{L_{\text{clustering}}} &\quad \textcolor{#bd601c}{\textbf{clustering loss}\text{: tight clusters, well apart from each other}}
\end{aligned}
```

An occupancy grid gives the probability that something fills each voxel. Navigation and collision checks use it. 3D U-Net repeats the U-Net skip connections with 3D convolutions.

```math
o_{i,j,k} = \textcolor{#7d6cc4}{\sigma}(\text{MLP}(\textcolor{#168874}{\mathbf{f}_{i,j,k}})), \qquad \mathbf{F}_{\text{decoder}}^{(i)} = \text{UpConv3D}(\textcolor{#168874}{\mathbf{F}_{\text{decoder}}^{(i-1)}}) \oplus \textcolor{#168874}{\mathbf{F}_{\text{encoder}}^{(i)}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\sigma} &\quad \textcolor{#7d6cc4}{\textbf{sigmoid}\text{: turns the score into an occupancy probability}}
\\ \textcolor{#168874}{\mathbf{f}_{i,j,k}} &\quad \textcolor{#168874}{\textbf{voxel feature}\text{: feature of voxel }(i, j, k)}
\\ \textcolor{#168874}{\mathbf{F}_{\text{decoder}}^{(i-1)}} &\quad \textcolor{#168874}{\textbf{decoder features}\text{: output of the coarser level}}
\\ \textcolor{#168874}{\mathbf{F}_{\text{encoder}}^{(i)}} &\quad \textcolor{#168874}{\textbf{skip features}\text{: encoder output at the same scale}}
\end{aligned}
```

$`\mathbf{f}_i^{(L)}`$ is the PointNet++ feature of point $`i`$. $`L_{\text{offset}}`$ makes points predict vectors to their instance center (PointGroup).
$`o_{i,j,k} \in [0, 1]`$ is the occupancy probability of voxel $`(i, j, k)`$.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| R-CNN | Compute time is free. | 2,000 CNN passes per image. Three separate training stages. |
| Fast R-CNN | External proposals are good and cheap. | Selective search takes seconds per image and cannot learn. |
| Selective search | Fixed heuristics fit the domain. | It cannot adapt to a specific data set or task. |
| RPN anchors | The anchor scales and ratios cover the objects. | Unusual sizes get no positive anchor (Judgment). |
| NMS | Duplicates overlap strongly. Distinct objects do not. | Judgment: it removes true objects that overlap in a dense scene. |
| YOLO grid | At most one object class per cell. | Several small objects in one cell stay undetected. |
| YOLO box predictors | A fixed count of $`B`$ boxes per cell. | Unusual aspect ratios. Coarse localization from the grid. |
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
| 3D detection with 7-parameter boxes | Not used directly. No lidar or depth input exists. | Useful with a later depth camera: cube pose as $`(x, y, z, l, w, h, \theta)`$ for a scripted grasp baseline. |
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
| What does the RPN predict at each position? | An objectness score and box refinements for $`k`$ anchors. |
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
