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

A convolution layer slides a small learned filter over the image. Each output is the weighted sum of the pixels under the filter.
A vision policy uses it to find edges and object parts at any image position.

```math
Y_{i,j} = \sum_{u=0}^{\textcolor{#7d6cc4}{m}-1} \sum_{v=0}^{\textcolor{#7d6cc4}{n}-1} \textcolor{#168874}{X_{i+u, j+v}} \cdot \textcolor{#3078db}{W_{u,v}} + \textcolor{#3078db}{b}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{m, n} &\quad \textcolor{#7d6cc4}{\textbf{filter size}\text{: the filter covers }m \times n\text{ pixels}}
\\ \textcolor{#168874}{X_{i+u, j+v}} &\quad \textcolor{#168874}{\textbf{input image}\text{: the pixel under filter entry }(u, v)}
\\ \textcolor{#3078db}{W_{u,v}} &\quad \textcolor{#3078db}{\textbf{filter}\text{: learned weights, the same at every position}}
\\ \textcolor{#3078db}{b} &\quad \textcolor{#3078db}{\textbf{bias}\text{: learned offset added to each output}}
\end{aligned}
```

An RGB image has three channels: red, green and blue. The filter then also sums over the channels.

```math
Y_{i,j} = \sum_{c=0}^{\textcolor{#7d6cc4}{C}-1} \sum_{u=0}^{m-1} \sum_{v=0}^{n-1} \textcolor{#168874}{X_{i+u, j+v, c}} \cdot \textcolor{#3078db}{W_{u,v,c}} + \textcolor{#3078db}{b}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{channel count}\text{: 3 for an RGB image}}
\\ \textcolor{#168874}{X_{i+u, j+v, c}} &\quad \textcolor{#168874}{\textbf{input image}\text{: the pixel value in channel }c}
\\ \textcolor{#3078db}{W_{u,v,c}} &\quad \textcolor{#3078db}{\textbf{filter}\text{: }m \times n \times C\text{ learned weights}}
\\ \textcolor{#3078db}{b} &\quad \textcolor{#3078db}{\textbf{bias}\text{: learned offset added to each output}}
\end{aligned}
```

$`X`$ is the input. $`W`$ is the learned filter of size $`m \times n`$ (or $`m \times n \times C`$). $`b`$ is the bias. $`(i, j)`$ is the output position.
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
| Pooling layer | Replaces local outputs with a summary statistic: maximum or mean. $`N`$ activation maps in, $`N`$ maps out. |
| Effect of pooling | Robustness to small translations, smaller input for later layers, variable image size. |
| Fully connected layers | A standard network at the end. It does the classification or regression on the condensed representation. |

### Notable CNN architectures

| Architecture | Contribution |
|---|---|
| AlexNet (2012) | First deep CNN with a breakthrough on ImageNet. Popularized ReLU and dropout. |
| ResNet (2015) | Residual connections. Training of up to 152 layers with no vanishing gradients. |
| YOLO | Detection as one regression problem. Real-time object detection. |

### Tokens and embeddings

1. Convert the raw input into tokens. An image patch of size $`P \times P`$ with $`C`$ channels gives a vector of size $`CP^2`$.
2. Map each token to an embedding vector with a learned linear operation.
3. Add a positional embedding to each embedding vector.
4. Stack the vectors as rows of $`X^0 \in \mathbb{R}^{N \times D}`$.

$`N`$ is the context size. $`D`$ is the embedding dimension. Self-attention is permutation invariant, thus the positional embedding is necessary.

### Scaled dot-product self-attention

Self-attention compares the query of each token with the key of every token. After the softmax, the match scores weight an average of the value rows.
A robot policy such as ACT uses it to relate camera features, joint state and action queries.

```math
O = \text{Attention}(Q, K, V) = \textcolor{#7d6cc4}{\text{softmax}}\left(\frac{\textcolor{#168874}{Q K^\top}}{\textcolor{#7d6cc4}{\sqrt{d_k}}}\right) \textcolor{#168874}{V}, \qquad Q = X \textcolor{#3078db}{W_Q}, \quad K = X \textcolor{#3078db}{W_K}, \quad V = X \textcolor{#3078db}{W_V}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\text{softmax}} &\quad \textcolor{#7d6cc4}{\textbf{softmax}\text{: turns each row into weights with sum 1}}
\\ \textcolor{#168874}{Q K^\top} &\quad \textcolor{#168874}{\textbf{match scores}\text{: how well each query fits each key}}
\\ \textcolor{#7d6cc4}{\sqrt{d_k}} &\quad \textcolor{#7d6cc4}{\textbf{scale}\text{: keeps the softmax from getting too peaked}}
\\ \textcolor{#168874}{V} &\quad \textcolor{#168874}{\textbf{values}\text{: the content that the weights average}}
\\ \textcolor{#3078db}{W_Q, W_K, W_V} &\quad \textcolor{#3078db}{\textbf{learned matrices}\text{: map the input }X\text{ to }Q, K, V}
\end{aligned}
```

Drag the numbers in [`interactive_math/learning/05_attention.py`](../../../interactive_math/learning/05_attention.py).

$`Q \in \mathbb{R}^{m \times d_k}`$ is the query matrix. $`K \in \mathbb{R}^{n \times d_k}`$ is the key matrix. $`V \in \mathbb{R}^{n \times d_v}`$ is the value matrix.
$`O \in \mathbb{R}^{m \times d_v}`$ is the output. $`W_Q`$, $`W_K`$, $`W_V`$ are learned. The softmax normalizes each row.
Each output row is a weighted sum of all value vectors.
Multi-head attention runs $`h`$ such mechanisms in parallel with parameters $`W_Q^i`$, $`W_K^i`$, $`W_V^i`$.
It concatenates the outputs and multiplies them by a learned matrix $`W_O`$.
Use it to let each token collect context from all other tokens.

### Transformer layer

A Transformer layer adds the attention output back to its input. This residual connection lets gradients flow easily during training.

```math
\bar{X} = \textcolor{#168874}{X} + \textcolor{#3078db}{\text{MultiHeadAttention}}(X), \qquad \tilde{X} = \textcolor{#7d6cc4}{\text{LayerNorm}}(\bar{X})
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{X} &\quad \textcolor{#168874}{\textbf{residual connection}\text{: the input, added back unchanged}}
\\ \textcolor{#3078db}{\text{MultiHeadAttention}} &\quad \textcolor{#3078db}{\textbf{attention}\text{: }h\text{ learned heads, run in parallel}}
\\ \textcolor{#7d6cc4}{\text{LayerNorm}} &\quad \textcolor{#7d6cc4}{\textbf{layer normalization}\text{: normalizes each row, stabilizes training}}
\end{aligned}
```

Next, a two-layer network transforms each token row on its own. A second residual connection and layer normalization follow.

```math
\text{FFN}(x) = \textcolor{#3078db}{W_2} \cdot \textcolor{#7d6cc4}{\text{ReLU}}(\textcolor{#3078db}{W_1} x + b_1) + b_2, \qquad X' = \textcolor{#7d6cc4}{\text{LayerNorm}}(\textcolor{#168874}{\tilde{X}} + \text{FFN}(\tilde{X}))
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{W_2} &\quad \textcolor{#3078db}{\textbf{second layer}\text{: learned, maps back to the row size }D}
\\ \textcolor{#7d6cc4}{\text{ReLU}} &\quad \textcolor{#7d6cc4}{\textbf{activation}\text{: sets negative values to zero}}
\\ \textcolor{#3078db}{W_1} &\quad \textcolor{#3078db}{\textbf{first layer}\text{: learned, usually expands the dimension}}
\\ \textcolor{#7d6cc4}{\text{LayerNorm}} &\quad \textcolor{#7d6cc4}{\textbf{layer normalization}\text{: normalizes each row, stabilizes training}}
\\ \textcolor{#168874}{\tilde{X}} &\quad \textcolor{#168874}{\textbf{residual connection}\text{: the input, added back unchanged}}
\end{aligned}
```

The feed-forward network acts on each row independently. Input and output have the same size $`N \times D`$.
Use a stack of these layers. The depth is a key hyperparameter.

### Unembedding layer for classification

The unembedding layer turns the final embedding into the task output. For classification, the output is one probability for each class.
A robot reads the object class from this output.

```math
\textcolor{#c05192}{o} = \textcolor{#7d6cc4}{\text{softmax}}(\textcolor{#168874}{x} \textcolor{#3078db}{W} + \textcolor{#3078db}{b})
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{o} &\quad \textcolor{#c05192}{\textbf{class probabilities}\text{: one per class, they sum to 1}}
\\ \textcolor{#7d6cc4}{\text{softmax}} &\quad \textcolor{#7d6cc4}{\textbf{softmax}\text{: turns the class scores into probabilities}}
\\ \textcolor{#168874}{x} &\quad \textcolor{#168874}{\textbf{selected embedding}\text{: for example the class token, after all layers}}
\\ \textcolor{#3078db}{W, b} &\quad \textcolor{#3078db}{\textbf{linear layer}\text{: learned, gives one score per class}}
\end{aligned}
```

$`x`$ is the selected embedding vector, for example the class token. $`o`$ is a probability distribution over the classes.

### Vision Transformer input

A Vision Transformer cuts the image into square patches. Each patch becomes one token, and a learned class token comes first.
Pre-trained ViTs supply the visual features of many manipulation policies.

```math
N = \frac{\textcolor{#7d6cc4}{HW}}{\textcolor{#7d6cc4}{P^2}}, \qquad X^0 = \left[ \textcolor{#3078db}{x_{\text{cls}}}, \; \textcolor{#168874}{x_1^p} + \textcolor{#3078db}{e_1^{\text{pos}}}, \; \textcolor{#168874}{x_2^p} + \textcolor{#3078db}{e_2^{\text{pos}}}, \; \ldots, \; \textcolor{#168874}{x_N^p} + \textcolor{#3078db}{e_N^{\text{pos}}} \right]
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{HW} &\quad \textcolor{#7d6cc4}{\textbf{image area}\text{: height times width, in pixels}}
\\ \textcolor{#7d6cc4}{P^2} &\quad \textcolor{#7d6cc4}{\textbf{patch area}\text{: pixels per patch, commonly }P = 16\text{ or }32}
\\ \textcolor{#3078db}{x_{\text{cls}}} &\quad \textcolor{#3078db}{\textbf{class token}\text{: learned extra token that gathers all patches}}
\\ \textcolor{#168874}{x_i^p} &\quad \textcolor{#168874}{\textbf{patch embeddings}\text{: flattened patches after a learned linear map}}
\\ \textcolor{#3078db}{e_i^{\text{pos}}} &\quad \textcolor{#3078db}{\textbf{positional embeddings}\text{: learned code of the 2D patch position}}
\end{aligned}
```

$`H \times W`$ is the image size. $`P`$ is the patch size, commonly 16 or 32. $`x_{\text{cls}}`$ is the learnable class token.
$`x_i^p`$ are the linearly embedded patches. $`e_i^{\text{pos}}`$ are learnable 2D positional embeddings.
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
| Unordered set $`\{\mathbf{p}_1, \ldots, \mathbf{p}_N\}`$, $`\mathbf{p}_i \in \mathbb{R}^d`$ | The network must be permutation invariant. |
| Variable cardinality, 1,000 to 100,000 points | Batch processing is hard. |
| Sparse and irregular | Local neighborhoods differ. Most of the space is empty. |

### PointNet

PointNet reads the point cloud of a lidar or a depth camera. It applies one shared MLP to each point.
A maximum over all points gives one global feature that ignores the point order.

```math
h_i = \textcolor{#3078db}{\text{MLP}}(\textcolor{#168874}{p_i}), \qquad \textcolor{#168874}{g} = \textcolor{#7d6cc4}{\max_{i = 1, \ldots, N}} h_i, \qquad \textcolor{#7d6cc4}{\max_i} h_{\sigma(i)} = \textcolor{#7d6cc4}{\max_i} h_i
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\text{MLP}} &\quad \textcolor{#3078db}{\textbf{shared MLP}\text{: the same learned weights for each point}}
\\ \textcolor{#168874}{p_i} &\quad \textcolor{#168874}{\textbf{point}\text{: 3D coordinates of point }i}
\\ \textcolor{#168874}{g} &\quad \textcolor{#168874}{\textbf{global feature}\text{: one vector for the whole cloud}}
\\ \textcolor{#7d6cc4}{\max_i} &\quad \textcolor{#7d6cc4}{\textbf{max pooling}\text{: symmetric, so the point order does not matter}}
\end{aligned}
```

A small T-Net predicts a matrix that aligns the cloud to a standard orientation. A loss term keeps this matrix near orthogonal, so it does not degenerate.

```math
\textcolor{#3078db}{T} = \text{T-Net}(\textcolor{#168874}{\{p_1, p_2, \ldots, p_N\}}), \qquad L_{\text{reg}} = \left\| \textcolor{#bd601c}{I - T T^T} \right\|_F^2
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{T} &\quad \textcolor{#3078db}{\textbf{transform}\text{: predicted matrix that aligns points or features}}
\\ \textcolor{#168874}{\{p_1, p_2, \ldots, p_N\}} &\quad \textcolor{#168874}{\textbf{point cloud}\text{: all }N\text{ input points}}
\\ \textcolor{#bd601c}{I - T T^T} &\quad \textcolor{#bd601c}{\textbf{orthogonality error}\text{: zero when }T\text{ is orthogonal}}
\end{aligned}
```

$`h_i \in \mathbb{R}^k`$ is the feature of point $`p_i`$. All points share the MLP parameters. $`g`$ is the global feature. $`\sigma`$ is any permutation.
$`T`$ is $`3 \times 3`$ for the input transform and $`64 \times 64`$ for the feature transform. $`\lVert \cdot \rVert_F`$ is the Frobenius norm.

1. Align the input points with the input transform $`T`$.
2. Apply the shared MLP to each point.
3. Align the features with the feature transform.
4. Take the element-wise maximum over all points.
5. Add $`L_{\text{reg}}`$ to the loss. It keeps $`T`$ near orthogonal.

Use it for global shape features. It misses local geometric structure.

### PointNet++ set abstraction and feature propagation

1. Sampling: select $`N' \lt N`$ representative points with farthest point sampling.
2. Grouping: collect the neighbors of each representative point with a ball query of radius $`r`$, or with $`k`$ nearest neighbors.
3. Feature extraction: apply a PointNet to each local region.
4. Repeat steps 1 to 3. The result is a feature pyramid.
5. For point-wise output, propagate the features back with inverse distance weighted interpolation and skip connections.

```math
f^{(j)}(x) = \frac{\sum_{i=1}^{k} \textcolor{#c05192}{w_i(x)} \textcolor{#168874}{f_i^{(j-1)}}}{\textcolor{#7d6cc4}{\sum_{i=1}^{k} w_i(x)}}, \qquad \textcolor{#c05192}{w_i(x)} = \frac{1}{d(x, x_i)^p}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{w_i(x)} &\quad \textcolor{#c05192}{\textbf{weight}\text{: larger for a closer neighbor}}
\\ \textcolor{#168874}{f_i^{(j-1)}} &\quad \textcolor{#168874}{\textbf{neighbor feature}\text{: feature of neighbor }i\text{ at layer }j-1}
\\ \textcolor{#7d6cc4}{\textstyle\sum_{i=1}^{k} w_i(x)} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: makes the weights sum to 1}}
\end{aligned}
```

$`f^{(j)}`$ are the features at layer $`j`$. $`d(x, x_i)`$ is the distance between points. $`p`$ is typically 2.

### DGCNN edge convolution

Edge convolution updates each point from its neighbors in a graph. A learned function sees each neighbor relative to the point.
This captures the local shape that PointNet misses.

```math
x_i' = \textcolor{#7d6cc4}{\max_{j : (i,j) \in \mathcal{E}}} \textcolor{#3078db}{h_\theta}(\textcolor{#168874}{x_i}, \textcolor{#168874}{x_j - x_i})
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\textstyle\max_{j : (i,j) \in \mathcal{E}}} &\quad \textcolor{#7d6cc4}{\textbf{max over edges}\text{: element-wise, over all neighbors }j\text{ of }i}
\\ \textcolor{#3078db}{h_\theta} &\quad \textcolor{#3078db}{\textbf{edge function}\text{: learned, typically an MLP}}
\\ \textcolor{#168874}{x_i} &\quad \textcolor{#168874}{\textbf{center feature}\text{: the feature of point }i\text{ itself}}
\\ \textcolor{#168874}{x_j - x_i} &\quad \textcolor{#168874}{\textbf{edge feature}\text{: neighbor relative to the center point}}
\end{aligned}
```

$`x_i`$, $`x_j`$ are the features of connected points. $`h_\theta`$ is a learnable function, typically an MLP.
The network updates the edge set $`\mathcal{E}`$ after each layer by feature similarity. The neighborhood search costs $`O(N^2)`$.

### Grid representations

| Representation | Grid | Memory | Strength | Weakness |
|---|---|---|---|---|
| Voxel | $`L \times W \times H`$ cells of size $`v_l \times v_w \times v_h`$ | $`O(L \times W \times H)`$ | Full 3D neighborhood relations. | Expensive 3D convolutions. |
| Pillar | $`L \times W`$ vertical columns (bird's-eye view, 2.5D) | $`O(L \times W)`$ | Mature 2D CNNs apply. | Loses vertical structure. |

### 3D convolution

A 3D convolution slides a learned 3D filter through a voxel grid. Each output is the weighted sum of the voxels under the filter.
It learns features of the full 3D shape of objects.

```math
Y_{i,j,k} = \sum_{u=0}^{\textcolor{#7d6cc4}{k_x} - 1} \sum_{v=0}^{\textcolor{#7d6cc4}{k_y} - 1} \sum_{w=0}^{\textcolor{#7d6cc4}{k_z} - 1} \textcolor{#168874}{X_{i+u, j+v, k+w}} \cdot \textcolor{#3078db}{W_{u,v,w}} + \textcolor{#3078db}{b}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{k_x, k_y, k_z} &\quad \textcolor{#7d6cc4}{\textbf{filter size}\text{: common sizes are }3 \times 3 \times 3\text{ and }1 \times 1 \times 1}
\\ \textcolor{#168874}{X_{i+u, j+v, k+w}} &\quad \textcolor{#168874}{\textbf{input volume}\text{: the voxel under filter entry }(u, v, w)}
\\ \textcolor{#3078db}{W_{u,v,w}} &\quad \textcolor{#3078db}{\textbf{filter}\text{: learned weights, the same at every position}}
\\ \textcolor{#3078db}{b} &\quad \textcolor{#3078db}{\textbf{bias}\text{: learned offset added to each output}}
\end{aligned}
```

$`(k_x, k_y, k_z)`$ is the filter size. Common sizes are $`3 \times 3 \times 3`$ and $`1 \times 1 \times 1`$.
The receptive field grows cubically with depth.
A sparse convolution computes only on occupied voxels and their neighborhoods. Its memory is proportional to the occupied voxel count.
Example 9.4.1: a $`100 \times 100 \times 10`$ m volume at 10 cm gives $`1000 \times 1000 \times 100`$ = 100 million voxels per layer.

### VoxelNet and PointPillars

VoxelNet encodes the varying number of points in each voxel into one fixed-size feature. The 3D convolutions of a lidar detector need these fixed-size features.

```math
f_i = \textcolor{#3078db}{\text{MLP}}(\textcolor{#168874}{p_i}), \qquad \textcolor{#3078db}{\bar{p}} = \frac{1}{n} \sum_{i=1}^{n} \textcolor{#168874}{p_i}, \qquad \textcolor{#168874}{v} = \textcolor{#7d6cc4}{\max_{i = 1, \ldots, n}} f_i
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\text{MLP}} &\quad \textcolor{#3078db}{\textbf{shared MLP}\text{: the same learned weights for each point}}
\\ \textcolor{#168874}{p_i} &\quad \textcolor{#168874}{\textbf{point}\text{: }x_i, y_i, z_i\text{ and reflectance }r_i}
\\ \textcolor{#3078db}{\bar{p}} &\quad \textcolor{#3078db}{\textbf{centroid}\text{: mean of the }n\text{ points in the voxel}}
\\ \textcolor{#168874}{v} &\quad \textcolor{#168874}{\textbf{voxel feature}\text{: fixed size, for any point count}}
\\ \textcolor{#7d6cc4}{\max_i} &\quad \textcolor{#7d6cc4}{\textbf{max pooling}\text{: symmetric, so the point order does not matter}}
\end{aligned}
```

1. Voxelize the point cloud. Each point is $`p_i = (x_i, y_i, z_i, r_i)`$ with reflectance $`r_i`$.
2. Represent each point as $`[p_i, \; p_i - \bar{p}]`$ with the voxel centroid $`\bar{p}`$.
3. Apply the point-wise MLP of the Voxel Feature Encoding (VFE) layer.
4. Take the element-wise maximum. The result is the voxel feature $`v`$.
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
| PointNet T-Net | $`T`$ stays near orthogonal. | Without $`L_{\text{reg}}`$ the transformation degenerates. |
| PointNet++, DGCNN | A moderate point count. | Recursive sampling and $`O(N^2)`$ neighbor search are prohibitive for millions of points. Memory access is irregular on a GPU. |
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
| Transformer layer, self-attention | ACT encoder and decoder over image features, joint state and action queries. | Map the ACT tokens to $`X^0`$: which rows are image features, which rows are state. |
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
| How many tokens does a ViT make from an $`H \times W`$ image? | $`N = HW/P^2`$ patches, plus one class token. |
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
