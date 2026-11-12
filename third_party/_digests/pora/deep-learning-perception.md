# Deep Learning Architectures for Perception

Source: <https://porabook.com/book/deep-learning-perception/>. Book part: perception, chapter 9. Notebook folder: `third_party/pora-exercises/ch09/`.

## Core Idea

Hand-made features (chapter 8) need manual design for each task. Deep networks learn the features from data.
The chapter presents four architecture families as feature extractors: CNN, Transformer, point-based network, voxel-based network.
Keep one mental model: match the built-in structure of the network to the structure of the data.
A CNN assumes a regular grid and spatial locality. A Transformer assumes only a set of tokens and needs more data.
A point-based network assumes an unordered set and must be permutation invariant.
A voxel-based network converts the set into a grid and trades precision for speed.

## Chapter Map

```mermaid
flowchart TD
    A[Chapter 8: convolution filters] --> B[9.1 CNN: convolution, pooling, fully connected layers]
    B --> B1[AlexNet, ResNet, YOLO]
    C[9.2.1 Transformer: tokens, embeddings, self-attention, layer] --> D[9.2.2 Vision Transformer: patches, class token, 2D positions]
    D --> D1[Pre-train on large data, then fine-tune]
    E[9.3.1 Point cloud: unordered, variable size, sparse] --> F[9.3.2 PointNet: shared MLP, max aggregation, T-Net]
    F --> G[9.3.3 PointNet++ and DGCNN: local structure]
    G --> H[9.3.4 Cost limits of point-based methods]
    H --> I[9.4.1 Voxel and pillar grids]
    B --> I
    I --> J[9.4.2 3D convolution and sparse convolution]
    J --> K[9.4.3 VoxelNet, PointPillars, SECOND]
    B1 --> L[Chapter 10: detection and segmentation]
    D1 --> L
    K --> L
```

| Section | What it establishes |
|---|---|
| 9.1.1 Convolution Layers | Learned filters, stride, activation maps. Four benefits of convolution. |
| 9.1.2 Important CNN Components | Pooling layers, fully connected layers, end-to-end learning. |
| 9.1.3 Notable CNN Architectures | AlexNet, ResNet, YOLO and what each one introduced. |
| 9.2.1 Transformer Architecture Fundamentals | Tokens, embeddings, positional embeddings, self-attention, multi-head attention, the layer, the unembedding layer. |
| 9.2.2 Vision Transformers (ViTs) | Image patches as tokens. Data need. Pre-training and fine-tuning. Trade-offs against CNNs. |
| 9.3.1 Point Cloud Characteristics | Unordered sets, variable cardinality, sparse and irregular distribution. |
| 9.3.2 PointNet Architecture | Point-wise MLP, symmetric aggregation, transformation networks. |
| 9.3.3 Notable Point-Based Architectures | PointNet++ set abstraction and feature propagation. DGCNN edge convolution. |
| 9.3.4 Applications and Limitations | Features feed detection and segmentation. Cost grows badly with the point count. |
| 9.4.1 Grid-Based Representations | Voxels against pillars and their memory cost. |
| 9.4.2 3D Convolution Fundamentals | 3D convolution and sparse convolution. |
| 9.4.3 Notable Voxel-Based Architectures | VoxelNet, PointPillars, SECOND. |

## Key Results

### 2D convolution layer

$$Y_{i,j} = \sum_{u=0}^{m-1} \sum_{v=0}^{n-1} X_{i+u, j+v} \cdot W_{u,v} + b$$

$$Y_{i,j} = \sum_{c=0}^{C-1} \sum_{u=0}^{m-1} \sum_{v=0}^{n-1} X_{i+u, j+v, c} \cdot W_{u,v,c} + b$$

$X$ is the input. $W$ is the learned filter of size $m \times n$ (or $m \times n \times C$). $b$ is the bias. $(i, j)$ is the output position.
The stride is the shift of the filter between two positions. A nonlinear activation follows. The result is one activation map per filter.
Use it as the first stage for image inputs.

| Benefit of convolution | Meaning |
|---|---|
| Parameter sharing | The same filter parameters apply at all positions. The parameter count stays small. |
| Sparse interactions | The filter is smaller than the image. It detects small features with few operations. |
| Equivariance to translation | A shifted input gives a shifted output. |
| Variable input size | The layer accepts images of different sizes. |

### Pooling and fully connected layers

| Component | Function |
|---|---|
| Pooling layer | Replaces local outputs with a summary statistic: maximum or mean. $N$ activation maps in, $N$ maps out. |
| Effect of pooling | Robustness to small translations, smaller input for later layers, variable image size. |
| Fully connected layers | A standard network at the end. It does the classification or regression on the condensed representation. |

### Notable CNN architectures

| Architecture | Contribution |
|---|---|
| AlexNet (2012) | First deep CNN with a breakthrough on ImageNet. Popularized ReLU and dropout. |
| ResNet (2015) | Residual connections. Training of up to 152 layers with no vanishing gradients. |
| YOLO | Detection as one regression problem. Real-time object detection. |

### Tokens and embeddings

1. Convert the raw input into tokens. An image patch of size $P \times P$ with $C$ channels gives a vector of size $CP^2$.
2. Map each token to an embedding vector with a learned linear operation.
3. Add a positional embedding to each embedding vector.
4. Stack the vectors as rows of $X^0 \in \mathbb{R}^{N \times D}$.

$N$ is the context size. $D$ is the embedding dimension. Self-attention is permutation invariant, thus the positional embedding is necessary.

### Scaled dot-product self-attention

$$O = \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V, \qquad Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$

$Q \in \mathbb{R}^{m \times d_k}$ is the query matrix. $K \in \mathbb{R}^{n \times d_k}$ is the key matrix. $V \in \mathbb{R}^{n \times d_v}$ is the value matrix.
$O \in \mathbb{R}^{m \times d_v}$ is the output. $W_Q$, $W_K$, $W_V$ are learned. The softmax normalizes each row.
Each output row is a weighted sum of all value vectors.
Multi-head attention runs $h$ such mechanisms in parallel with parameters $W_Q^i$, $W_K^i$, $W_V^i$.
It concatenates the outputs and multiplies them by a learned matrix $W_O$.
Use it to let each token collect context from all other tokens.

### Transformer layer

$$\bar{X} = X + \text{MultiHeadAttention}(X), \qquad \tilde{X} = \text{LayerNorm}(\bar{X})$$

$$\text{FFN}(x) = W_2 \cdot \text{ReLU}(W_1 x + b_1) + b_2, \qquad X' = \text{LayerNorm}(\tilde{X} + \text{FFN}(\tilde{X}))$$

The feed-forward network acts on each row independently. Input and output have the same size $N \times D$.
Use a stack of these layers. The depth is a key hyperparameter.

### Unembedding layer for classification

$$o = \text{softmax}(x W + b)$$

$x$ is the selected embedding vector, for example the class token. $o$ is a probability distribution over the classes.

### Vision Transformer input

$$N = \frac{HW}{P^2}, \qquad X^0 = \left[ x_{\text{cls}}, \; x_1^p + e_1^{\text{pos}}, \; x_2^p + e_2^{\text{pos}}, \; \ldots, \; x_N^p + e_N^{\text{pos}} \right]$$

$H \times W$ is the image size. $P$ is the patch size, commonly 16 or 32. $x_{\text{cls}}$ is the learnable class token.
$x_i^p$ are the linearly embedded patches. $e_i^{\text{pos}}$ are learnable 2D positional embeddings.
Self-attention has quadratic complexity in the number of patches.

### ViT against CNN

| Topic | ViT | CNN |
|---|---|---|
| Inductive bias | None built in. It learns spatial relations from data. | Translation equivariance and local connectivity. |
| Small data (ImageNet-1K, 1.3 million images) | Typically below a CNN of similar size. | Competitive or superior. |
| Large data (ImageNet-21K, 14 million images, or more) | Matches or exceeds CNNs. Improves further with scale. | Does not improve with scale in the same way. |
| Standard training | Pre-train on large data, supervised or with masked image modeling. Then fine-tune. | Train on the task data. |
| Cost | Quadratic in the patch count. Swin uses local windows. | Efficient on resource-limited hardware in real time. |
| Robot practice | Use when a pre-trained model exists for the visual domain. | Use with limited data or a real-time limit. Hybrid CNN plus Transformer is common. |

### Point cloud properties

| Property | Consequence for the network |
|---|---|
| Unordered set $\{\mathbf{p}_1, \ldots, \mathbf{p}_N\}$, $\mathbf{p}_i \in \mathbb{R}^d$ | The network must be permutation invariant. |
| Variable cardinality, 1,000 to 100,000 points | Batch processing is hard. |
| Sparse and irregular | Local neighborhoods differ. Most of the space is empty. |

### PointNet

$$h_i = \text{MLP}(p_i), \qquad g = \max_{i = 1, \ldots, N} h_i, \qquad \max_i h_{\sigma(i)} = \max_i h_i$$

$$T = \text{T-Net}(\{p_1, p_2, \ldots, p_N\}), \qquad L_{\text{reg}} = \left\| I - T T^T \right\|_F^2$$

$h_i \in \mathbb{R}^k$ is the feature of point $p_i$. All points share the MLP parameters. $g$ is the global feature. $\sigma$ is any permutation.
$T$ is $3 \times 3$ for the input transform and $64 \times 64$ for the feature transform. $\| \cdot \|_F$ is the Frobenius norm.

1. Align the input points with the input transform $T$.
2. Apply the shared MLP to each point.
3. Align the features with the feature transform.
4. Take the element-wise maximum over all points.
5. Add $L_{\text{reg}}$ to the loss. It keeps $T$ near orthogonal.

Use it for global shape features. It misses local geometric structure.

### PointNet++ set abstraction and feature propagation

1. Sampling: select $N' < N$ representative points with farthest point sampling.
2. Grouping: collect the neighbors of each representative point with a ball query of radius $r$, or with $k$ nearest neighbors.
3. Feature extraction: apply a PointNet to each local region.
4. Repeat steps 1 to 3. The result is a feature pyramid.
5. For point-wise output, propagate the features back with inverse distance weighted interpolation and skip connections.

$$f^{(j)}(x) = \frac{\sum_{i=1}^{k} w_i(x) f_i^{(j-1)}}{\sum_{i=1}^{k} w_i(x)}, \qquad w_i(x) = \frac{1}{d(x, x_i)^p}$$

$f^{(j)}$ are the features at layer $j$. $d(x, x_i)$ is the distance between points. $p$ is typically 2.

### DGCNN edge convolution

$$x_i' = \max_{j : (i,j) \in \mathcal{E}} h_\theta(x_i, x_j - x_i)$$

$x_i$, $x_j$ are the features of connected points. $h_\theta$ is a learnable function, typically an MLP.
The network updates the edge set $\mathcal{E}$ after each layer by feature similarity. The neighborhood search costs $O(N^2)$.

### Grid representations

| Representation | Grid | Memory | Strength | Weakness |
|---|---|---|---|---|
| Voxel | $L \times W \times H$ cells of size $v_l \times v_w \times v_h$ | $O(L \times W \times H)$ | Full 3D neighborhood relations. | Expensive 3D convolutions. |
| Pillar | $L \times W$ vertical columns (bird's-eye view, 2.5D) | $O(L \times W)$ | Mature 2D CNNs apply. | Loses vertical structure. |

### 3D convolution

$$Y_{i,j,k} = \sum_{u=0}^{k_x - 1} \sum_{v=0}^{k_y - 1} \sum_{w=0}^{k_z - 1} X_{i+u, j+v, k+w} \cdot W_{u,v,w} + b$$

$(k_x, k_y, k_z)$ is the filter size. Common sizes are $3 \times 3 \times 3$ and $1 \times 1 \times 1$.
The receptive field grows cubically with depth.
A sparse convolution computes only on occupied voxels and their neighborhoods. Its memory is proportional to the occupied voxel count.
Example 9.4.1: a $100 \times 100 \times 10$ m volume at 10 cm gives $1000 \times 1000 \times 100$ = 100 million voxels per layer.

### VoxelNet and PointPillars

$$f_i = \text{MLP}(p_i), \qquad \bar{p} = \frac{1}{n} \sum_{i=1}^{n} p_i, \qquad v = \max_{i = 1, \ldots, n} f_i$$

1. Voxelize the point cloud. Each point is $p_i = (x_i, y_i, z_i, r_i)$ with reflectance $r_i$.
2. Represent each point as $[p_i, \; p_i - \bar{p}]$ with the voxel centroid $\bar{p}$.
3. Apply the point-wise MLP of the Voxel Feature Encoding (VFE) layer.
4. Take the element-wise maximum. The result is the voxel feature $v$.
5. Apply 3D convolutional middle layers.
6. Feed a Region Proposal Network that gives 3D box proposals.

PointPillars replaces steps 1 to 5: a Pillar Feature Network encodes each pillar, then a 2D CNN processes the pseudo-image.
SECOND adds sparse convolutions to the voxel pipeline.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| CNN | Regular grid, local and translation-equivariant structure. | It is weak on long-range dependencies across the image. |
| Max pooling | Small translations do not matter. | Judgment: it discards exact position, which a manipulation policy needs. |
| ViT | Large pre-training data. | On ImageNet-1K scale data it is below a CNN of similar size. |
| ViT at high resolution | The patch count stays small. | The cost is quadratic in the patch count. |
| Self-attention | A positional embedding gives the order. | Without it the model is blind to position. |
| Fine-tuning | Generic features transfer to the robot domain. | The decision depends on a pre-trained model for the specific visual domain. |
| PointNet | Global max aggregation is sufficient. | It misses local geometric patterns. |
| PointNet T-Net | $T$ stays near orthogonal. | Without $L_{\text{reg}}$ the transformation degenerates. |
| PointNet++, DGCNN | A moderate point count. | Recursive sampling and $O(N^2)$ neighbor search are prohibitive for millions of points. Memory access is irregular on a GPU. |
| Voxel grid | The cell size preserves the necessary detail. | A finer grid costs much more. Most cells are empty. |
| Pillar grid | Vertical structure is of low importance. | It loses vertical information that multi-level scenes need. |
| Dense 3D convolution | Most voxels hold data. | It wastes computation on empty space. Use sparse convolutions. |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| CNN encoder trained end-to-end | `SO101PickCubeVision`: `RslRlCNNCfg` and `RslRlCNNModelCfg` in `mujoco_playground/_src/rl/rsl_rl/env_rl_config.py`. Input: one 64 x 64 wrist RGB image. | Read the kernel, stride and channel values. Compute the output size by hand with the convolution formula. |
| CNN with limited data and a real-time limit | Same. PPO trains the encoder from zero on simulated images. | Keep the CNN. The chapter states that CNNs stay competitive with limited data and real-time limits. |
| Translation equivariance, pooling | The wrist camera pose randomization (`cam_pos`, `cam_quat`, `cam_fovy`). | Judgment: check how many pixels a 5 mm camera shift moves the cube at 64 x 64. Pool only after that scale. |
| ResNet with residual connections | ACT in `physical-ai-studio`: `vision_backbone = "resnet18"` with `ResNet18_Weights.IMAGENET1K_V1` (`policies/act/config.py`). | Keep the pre-trained weights. Fine-tune on your own episodes of both cameras. |
| Transformer layer, self-attention | ACT encoder and decoder over image features, joint state and action queries. | Map the ACT tokens to $X^0$: which rows are image features, which rows are state. |
| Positional embedding | ACT adds 2D positional embeddings to the ResNet feature map. | Remember that the two cameras need distinct positions or camera embeddings (Judgment). |
| ViT, pre-train then fine-tune | SmolVLA and Pi0.5 in `physical-ai-studio` use pre-trained vision-language backbones. | Fine-tune, do not train from zero. Fifty or more episodes is the studio advice. |
| Quadratic cost in the patch count | Inference rate of a VLA policy on the workstation GPU. | Measure the control rate at 640 x 480 input. Lower the resolution if it is below the 10 Hz of the RL policy. |
| Pre-trained ViT features for detection | `examples-monorepo` `sam3` and `VLSplat` (SAM3 masks, OpenCLIP `ViT-L-14`). | Use these as frozen models for success checks. Do not train them. |
| CNN and ViT encoders, acceleration | `examples-monorepo` `trtkit`: `export_onnx`, `ensure_engine`, `TensorRtRuntime`. | Export the PPO actor with its CNN. Build one TensorRT engine per GPU type. |
| Monocular depth networks | `examples-monorepo` `monoprior` and `zipdepth`. | They are ViT or CNN encoders with a dense unembedding head. Use them for coarse wrist depth. |
| PointNet, PointNet++, DGCNN | Not used directly. The pipeline has no point cloud input. | Useful after you add a depth camera: a point cloud policy or a 3D grasp detector. |
| Voxel and pillar networks, sparse convolution | Not used directly. | Useful for lidar perception in driving. A TSDF volume (`tsdf-rs`) is the nearest relative here. |
| Permutation invariance by a symmetric function | Not used directly. | Judgment: the same idea applies if a policy must consume a variable set of detected objects. |

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `ch09/exercises/cnn.ipynb` | `SimpleCNN` on CIFAR-10: two convolution layers with ReLU and max pooling, then two fully connected layers. You write the training loop. You read a confusion matrix and count the parameters. | 1 |
| `pytorch_tutorial` (course directory) | PyTorch basics that the notebook assumes. | Before 1, if necessary |
| `mujoco_playground/_src/rl/rsl_rl/env_rl_config.py` (Judgment) | Read the CNN config of the vision task after the notebook. Count its parameters. | 2 |

The notebook downloads CIFAR-10. Run the download cell on a login node. It uses a GPU when one is available.
The chapter has no exercise for Transformers or point clouds.

Self-check questions:

| Question | Answer from the chapter |
|---|---|
| Name the four benefits of convolution layers. | Parameter sharing, sparse interactions, translation equivariance, variable input size. |
| Why does a Transformer need positional embeddings? | Self-attention is permutation invariant and encodes no order or position. |
| How many tokens does a ViT make from an $H \times W$ image? | $N = HW/P^2$ patches, plus one class token. |
| Why does PointNet use max pooling? | It is a symmetric function, thus permutation invariant, and it is selective. |
| Why are sparse convolutions necessary? | Most voxels are empty. Dense 3D convolution wastes computation and memory on them. |

## Further Reading

| Reference | Why the chapter recommends it |
|---|---|
| Goodfellow, Bengio, Courville (2016), "Deep Learning" | Foundation for all architectures in the chapter. |
| Vaswani et al. (2017) | The Transformer architecture. |
| Dosovitskiy et al. (2021) | Vision Transformers. |
| Qi et al. (2017), PointNet | Point-based 3D perception. |
| Zhou and Tuzel (2018), VoxelNet | Voxel-based 3D perception. |
| Szeliski (2010) | Computer vision context for the learned methods. |
