# Computer Vision and Perception

*New bank, added 2026-09-10 after a frequency sweep of 2026 interview lists. Plain-language answers, ordered by how often each question is asked.*

**How interviewers probe this area.** Perception basics for robotics roles: CNNs, detection metrics, cameras and calibration, stereo, feature matching, 6D pose, state estimation (Kalman filters), SLAM, and making vision fast on edge hardware. Added because computer-vision and sensor-fusion questions are among the most common on robotics interview lists.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [Q1. How does a CNN work, and why are convolutions a good fit for images?](#q1) | Junior |
| 🔥🔥🔥 | [Q2. One-stage vs two-stage object detectors: YOLO vs Faster R-CNN?](#q2) | Junior |
| 🔥🔥🔥 | [Q3. Explain IoU, non-maximum suppression, and mAP.](#q3) | Junior |
| 🔥🔥🔥 | [Q7. Explain the pinhole camera model. How do you calibrate a camera?](#q7) | Senior |
| 🔥🔥🔥 | [Q12. Explain the Kalman filter. When do you need an EKF, UKF, or particle filter?](#q12) | Senior |
| 🔥🔥🔥 | [Q15. Make a vision model run in real time on an edge GPU (e.g. a 22M-param ViT at 30 FPS in 50 ms).](#q15) | Senior |
| 🔥🔥 | [Q4. Semantic vs instance vs panoptic segmentation?](#q4) | Junior |
| 🔥🔥 | [Q5. Vision Transformer vs CNN: what's the difference and when would you pick each?](#q5) | Senior |
| 🔥🔥 | [Q6. Which data augmentations do you use for vision, and what goes wrong for robot policies?](#q6) | Junior |
| 🔥🔥 | [Q8. What is hand-eye calibration, and why does it matter for a manipulation data pipeline?](#q8) | Senior |
| 🔥🔥 | [Q9. How does stereo depth work? What is epipolar geometry?](#q9) | Senior |
| 🔥🔥 | [Q10. How does feature matching work (SIFT, ORB), and what does RANSAC add?](#q10) | Junior |
| 🔥🔥 | [Q11. How would you estimate an object's 6D pose for grasping or insertion?](#q11) | Senior |
| 🔥🔥 | [Q13. What is SLAM, and what is loop closure?](#q13) | Senior |
| 🔥🔥 | [Q14. RGB vs depth vs point clouds for a precision-assembly policy?](#q14) | Senior |
| 🔥🔥 | [Q16. How do you make a vision system robust to lighting changes on a factory floor?](#q16) | Junior |

---

## 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="q1"></a>

### Q1. How does a CNN work, and why are convolutions a good fit for images?

**🔥🔥🔥 Asked constantly** · Junior · Reported: Nvidia (top-10) · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** A convolution slides a small learned filter over the image and computes a weighted sum at each position. The same filter is reused everywhere (weight sharing), so a feature learned in one corner works in another, and the parameter count stays small. Stacking conv, nonlinearity, and pooling layers grows the receptive field from edges to parts to objects.

> [!NOTE]
> **Picture it.** A stencil you slide across a page, lighting up wherever its pattern appears.

**Key points**

- Output size: (W − K + 2P)/S + 1.
- Params per layer: K·K·C_in·C_out (+ C_out biases).
- Translation equivariance comes from weight sharing; pooling adds some invariance.
- ReLU adds the nonlinearity; ResNets add skip connections to go deep.

**Formula**

```text
out = ⌊(W − K + 2P)/S⌋ + 1
```

> [!CAUTION]
> **Don't say:** Not being able to count parameters or compute output size (a common warm-up).

---

<a id="q2"></a>

### Q2. One-stage vs two-stage object detectors: YOLO vs Faster R-CNN?

**🔥🔥🔥 Asked constantly** · Junior · Reported: CV FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Two-stage detectors first propose candidate regions, then classify and refine each one: more accurate, especially for small objects, but slower. One-stage detectors like YOLO predict boxes and classes for a grid in one forward pass: fast enough for real time. Modern DETR-style detectors predict a set of boxes directly with a transformer and need no NMS.

> [!NOTE]
> **Picture it.** Two-stage: circle suspicious spots, then inspect each. One-stage: glance once and call everything out.

**Key points**

- Faster R-CNN: backbone → Region Proposal Network → RoI pooling → heads.
- YOLO/SSD: dense predictions + NMS; anchor-free variants are common now.
- For robots: latency budget usually decides; small parts may need higher resolution or a crop-and-refine stage.

> [!CAUTION]
> **Don't say:** Saying one is simply better without the speed/accuracy trade-off.

---

<a id="q3"></a>

### Q3. Explain IoU, non-maximum suppression, and mAP.

**🔥🔥🔥 Asked constantly** · Junior · Reported: CV FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** IoU is overlap area divided by union area of two boxes (0 to 1). NMS removes duplicate detections: keep the highest-scoring box, drop others with IoU above a threshold (often 0.5), repeat. mAP is the area under the precision-recall curve per class, averaged over classes, and in COCO also over IoU thresholds 0.5 to 0.95.

> [!NOTE]
> **Picture it.** IoU: how much two shadows overlap. NMS: when several people point at the same object, listen to the most confident one.

**Key points**

- NMS threshold too low merges neighboring objects; too high leaves duplicates.
- Soft-NMS lowers scores instead of deleting.
- IoU + NMS is a very common live-coding ask.

**Formula**

```text
IoU = |A ∩ B| / |A ∪ B|
```

> [!CAUTION]
> **Don't say:** Confusing precision with mAP, or forgetting NMS runs per class.

![IoU and non-maximum suppression](diagrams/iou.svg)

*IoU divides the shaded overlap by the total area the two boxes cover. NMS keeps the most confident box and drops boxes that overlap it too much.*

---

<a id="q7"></a>

### Q7. Explain the pinhole camera model. How do you calibrate a camera?

**🔥🔥🔥 Asked constantly** · Senior · Reported: Robotics perception lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** A 3D point is moved into the camera frame by the extrinsics (rotation R, translation t), then projected by the intrinsics K (focal lengths and principal point), then divided by depth. Lenses add distortion, modeled with a few coefficients. Calibrate by showing a checkerboard or ChArUco board in many poses and solving for K, distortion, and each board pose (Zhang's method).

> [!NOTE]
> **Picture it.** The camera is a box with a pinhole: light from each point travels in a straight line through the hole onto the back wall.

**Key points**

- Reprojection error below ~0.5 px is a good sign.
- Intrinsics don't change when you move the camera; extrinsics do.
- Record a calibration id per episode: a bumped camera silently breaks training data.

**Formula**

```text
s·[u, v, 1]ᵀ = K·[R | t]·[X, Y, Z, 1]ᵀ,   K = [[f_x, 0, c_x], [0, f_y, c_y], [0, 0, 1]]
```

> [!CAUTION]
> **Don't say:** Mixing up intrinsics and extrinsics.

![The pinhole camera, side view](diagrams/pinhole.svg)

*A 3D point at depth Z projects through the camera center onto the image plane at height f·X/Z. Intrinsics (f, cₓ, c_y) describe this projection; extrinsics (R, t) place the camera in the world.*

---

<a id="q12"></a>

### Q12. Explain the Kalman filter. When do you need an EKF, UKF, or particle filter?

**🔥🔥🔥 Asked constantly** · Senior · Reported: Robotics FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** It tracks a state and its uncertainty. Predict: move the state with a motion model; uncertainty grows. Update: compare with a measurement and blend, trusting whichever is less uncertain (the Kalman gain). It's optimal for linear models with Gaussian noise. Nonlinear: EKF linearizes, UKF propagates sample points. Multimodal beliefs (e.g. "I'm in one of two hallways"): particle filter.

> [!NOTE]
> **Picture it.** Dead reckoning on a boat, corrected every time you spot a lighthouse, trusting the lighthouse more when your estimate is shaky.

**Key points**

- Sensor fusion classic: fast IMU for prediction, slower camera/GPS for updates.
- Tune Q (process noise) and R (measurement noise); bad values = lag or jitter.
- Check the innovation (measurement − prediction) to detect outliers.

**Formula**

```text
K = P⁻Hᵀ(HP⁻Hᵀ + R)⁻¹     x = x⁻ + K(z − Hx⁻)     P = (I − KH)P⁻
```

> [!CAUTION]
> **Don't say:** Not being able to say what the Kalman gain trades off.

---

<a id="q15"></a>

### Q15. Make a vision model run in real time on an edge GPU (e.g. a 22M-param ViT at 30 FPS in 50 ms).

**🔥🔥🔥 Asked constantly** · Senior · Reported: NVIDIA (ViT at 30 FPS) · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Measure first: profile each stage (preprocessing, inference, postprocessing). Then export to TensorRT, lower precision (FP16, then INT8/FP8 with calibration), lower the input resolution or crop to the region of interest, prune or distill to a smaller student, batch cameras, and keep preprocessing on the GPU. Validate accuracy after every step.

> [!NOTE]
> **Picture it.** Packing for a short flight: measure what's heavy, then shrink the biggest items first.

**Key points**

- Pinned memory and CUDA streams to overlap copies with compute.
- Distillation: small student trained to match a big teacher.
- Engines are tied to GPU architecture and TensorRT version.

> [!CAUTION]
> **Don't say:** "Just use a smaller model" with no profiling or accuracy check.

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="q4"></a>

### Q4. Semantic vs instance vs panoptic segmentation?

**🔥🔥 Common** · Junior · Reported: CV FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Semantic segmentation labels every pixel with a class but doesn't separate objects (all cups are "cup"). Instance segmentation separates each object but usually only for countable things (cup #1, cup #2). Panoptic does both: every pixel gets a class, and countable objects also get an instance id.

> [!NOTE]
> **Picture it.** Semantic: color all people red. Instance: give each person their own color. Panoptic: also color the road and sky.

**Key points**

- U-Net / DeepLab for semantic; Mask R-CNN for instance.
- SAM-style promptable models give class-agnostic masks you can pair with a detector (e.g. GroundedSAM).
- For grasping: instance masks tell you which object to pick.

> [!CAUTION]
> **Don't say:** Saying semantic segmentation can count objects.

---

<a id="q5"></a>

### Q5. Vision Transformer vs CNN: what's the difference and when would you pick each?

**🔥🔥 Common** · Senior · Reported: CV FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** A ViT cuts the image into patches, embeds each as a token, and uses attention so any patch can look at any other from the first layer. CNNs build in locality and translation equivariance, so they learn from less data. ViTs scale better with lots of data and pretraining; CNNs are often cheaper and stronger on small datasets and edge devices.

> [!NOTE]
> **Picture it.** A CNN reads a page through a magnifying glass moving outward; a ViT sees the whole page at once but needs more experience to know where to look.

**Key points**

- ViT cost grows with (number of patches)², so resolution is expensive.
- Pretrained encoders (DINOv2, SigLIP, CLIP) are standard features for robot policies.
- HIL-SERL uses a pretrained ResNet-10 so the critic doesn't learn vision from scratch.

> [!CAUTION]
> **Don't say:** "Transformers are always better."

---

<a id="q6"></a>

### Q6. Which data augmentations do you use for vision, and what goes wrong for robot policies?

**🔥🔥 Common** · Junior · Reported: CV FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Standard ones: random crops and shifts, color jitter, blur, noise, cutout. For robot policies, augment in ways that don't change the correct action. Horizontal flips flip left and right, so the action must flip too or the label is wrong. Random-shift/crop is a strong default for image-based policies.

> [!NOTE]
> **Picture it.** Showing the model the same cup under different lighting so it learns "cup", not "this lighting".

**Key points**

- Augmentation edits a fixed labeled dataset; domain randomization changes the simulator.
- Generative augmentation (ROSIE, GenAug) inpaints new objects and backgrounds.
- Augment consistently across time within a chunk or history window.

> [!CAUTION]
> **Don't say:** Using flips or rotations that silently invalidate the action labels.

---

<a id="q8"></a>

### Q8. What is hand-eye calibration, and why does it matter for a manipulation data pipeline?

**🔥🔥 Common** · Senior · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** It finds the fixed transform between the camera and the robot: camera-to-gripper for a wrist camera, camera-to-base for a fixed camera. Move the robot to many poses while the camera sees a calibration target, then solve AX = XB. Errors here turn directly into grasp and insertion errors, and into mislabeled 3D training data.

> [!NOTE]
> **Picture it.** Knowing exactly where your eyes are relative to your hand, so what you see matches where you reach.

**Key points**

- Eye-in-hand (wrist camera) vs eye-to-hand (fixed camera).
- Use varied rotations, not just translations, or the problem is poorly conditioned.
- Re-verify after any maintenance; log a calibration id per episode.

**Formula**

```text
A·X = X·B
```

> [!CAUTION]
> **Don't say:** Treating calibration as one-time setup.

---

<a id="q9"></a>

### Q9. How does stereo depth work? What is epipolar geometry?

**🔥🔥 Common** · Senior · Reported: Robotics perception lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Two cameras a known distance apart (the baseline) see the same point at slightly different horizontal positions. That shift is the disparity; depth is focal length × baseline / disparity. Epipolar geometry says a point in one image must lie on a specific line in the other, so matching is a 1D search along that line (a row, after rectification).

> [!NOTE]
> **Picture it.** Hold a finger up and close one eye, then the other: it jumps. Closer things jump more.

**Key points**

- Depth error grows with the square of distance.
- Fundamental matrix F (pixels) / essential matrix E (calibrated): x'ᵀ F x = 0.
- Struggles on textureless or shiny surfaces; active IR pattern projectors help (common on industrial parts).

**Formula**

```text
Z = f·B / d        x'ᵀ·F·x = 0
```

> [!CAUTION]
> **Don't say:** Not knowing depth error grows with distance.

---

<a id="q10"></a>

### Q10. How does feature matching work (SIFT, ORB), and what does RANSAC add?

**🔥🔥 Common** · Junior · Reported: CV FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Detect distinctive keypoints (corners, blobs), describe the patch around each with a vector (SIFT: float, ORB: binary and fast), and match descriptors between images by nearest neighbor with a ratio test. Many matches will be wrong, so RANSAC repeatedly fits the geometric model (homography, fundamental matrix, pose) to random minimal subsets and keeps the one most matches agree with.

> [!NOTE]
> **Picture it.** RANSAC is asking random small groups what happened and trusting the story most witnesses agree with.

**Key points**

- Homography: 4 point pairs; fundamental matrix: 7-8.
- Learned alternatives: SuperPoint + LightGlue.
- Used in visual odometry, SLAM, stitching, and pose estimation.

> [!CAUTION]
> **Don't say:** Fitting least-squares to all matches and letting outliers win.

---

<a id="q11"></a>

### Q11. How would you estimate an object's 6D pose for grasping or insertion?

**🔥🔥 Common** · Senior · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** From an image: detect 2D keypoints of a known model and solve PnP for rotation and translation. From depth: segment the object, then register the CAD model to the point cloud (a global method to initialize, ICP to refine). Learned methods (FoundationPose-style) do it directly. For tight-tolerance insertion, vision gets you close and force control finishes the job.

> [!NOTE]
> **Picture it.** Fitting a known puzzle piece onto its photo until every edge lines up.

**Key points**

- ICP needs a decent starting guess; it finds the nearest local fit.
- Symmetric objects have multiple valid poses: handle in the loss or metric.
- Vision is ~0.5-1 mm; assembly needs 0.01-0.1 mm, hence compliance.

> [!CAUTION]
> **Don't say:** Promising sub-0.1 mm from vision alone.

---

<a id="q13"></a>

### Q13. What is SLAM, and what is loop closure?

**🔥🔥 Common** · Senior · Reported: Robotics FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** SLAM builds a map while estimating the robot's pose in it. Front end: track features or scans to get odometry. Back end: optimize a pose graph so all constraints agree. Odometry drifts over time; loop closure recognizes a place you've seen before and adds a constraint that snaps the accumulated drift back.

> [!NOTE]
> **Picture it.** Walking a dark building with a notebook: your sketch drifts, until you recognize the lobby again and fix the whole map.

**Key points**

- Visual (ORB-SLAM3), lidar (LIO-SAM), visual-inertial variants.
- Wrong loop closures are catastrophic: verify geometrically.
- UMI uses SLAM on a hand-held gripper's GoPro to get pose labels without a robot.

> [!CAUTION]
> **Don't say:** Not knowing why drift happens or what loop closure fixes.

---

<a id="q14"></a>

### Q14. RGB vs depth vs point clouds for a precision-assembly policy?

**🔥🔥 Common** · Senior · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** RGB carries texture and semantics (which part, which label) and has the biggest sim-to-real gap. Depth and point clouds carry geometry, generalize better across appearance, and transfer better from sim, but struggle on shiny or black parts. A common recipe: RGB for the semantic part, depth/point cloud or keypoints for geometry, plus force-torque for the final contact.

> [!NOTE]
> **Picture it.** Recognizing a key by its color vs by its shape. For fitting the lock, shape matters.

**Key points**

- Point-cloud students are common in teacher-student sim-to-real (RialTo).
- Calibration burden rises with 3D inputs.
- Always cite an ablation for your choice.

> [!CAUTION]
> **Don't say:** Picking one modality with no trade-off.

---

<a id="q16"></a>

### Q16. How do you make a vision system robust to lighting changes on a factory floor?

**🔥🔥 Common** · Junior · Reported: CV FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Control what you can (enclosures, diffuse lights, polarizers for shiny metal), then make the model robust: augment brightness, contrast, and color; collect data across shifts and seasons; normalize inputs; prefer depth or active illumination where appearance swings. Monitor input statistics in deployment to catch drift.

> [!NOTE]
> **Picture it.** A photographer brings their own lights instead of hoping for good weather.

**Key points**

- HDR or exposure bracketing for reflective parts.
- Domain randomization of lighting in sim.
- Treat lighting as an explicit eval condition, not an afterthought.

> [!CAUTION]
> **Don't say:** Relying only on augmentation for a problem better fixed by hardware.

---

## 60-second cheat sheet

1. **Q1. How does a CNN work, and why are convolutions a good fit for images?** A convolution slides a small learned filter over the image and computes a weighted sum at each position. `out = ⌊(W − K + 2P)/S⌋ + 1`
2. **Q2. One-stage vs two-stage object detectors: YOLO vs Faster R-CNN?** Two-stage detectors first propose candidate regions, then classify and refine each one: more accurate, especially for small objects, but slower.
3. **Q3. Explain IoU, non-maximum suppression, and mAP.** IoU is overlap area divided by union area of two boxes (0 to 1). `IoU = |A ∩ B| / |A ∪ B|`
4. **Q7. Explain the pinhole camera model. How do you calibrate a camera?** A 3D point is moved into the camera frame by the extrinsics (rotation R, translation t), then projected by the intrinsics K (focal lengths and principal point), then divided by depth. `s·[u, v, 1]ᵀ = K·[R | t]·[X, Y, Z, 1]ᵀ,`
5. **Q12. Explain the Kalman filter. When do you need an EKF, UKF, or particle…** It tracks a state and its uncertainty. `K = P⁻Hᵀ(HP⁻Hᵀ + R)⁻¹`
6. **Q15. Make a vision model run in real time on an edge GPU (e.g. a 22M-param…** Measure first: profile each stage (preprocessing, inference, postprocessing).
7. **Q4. Semantic vs instance vs panoptic segmentation?** Semantic segmentation labels every pixel with a class but doesn't separate objects (all cups are "cup").
8. **Q5. Vision Transformer vs CNN: what's the difference and when would you…** A ViT cuts the image into patches, embeds each as a token, and uses attention so any patch can look at any other from the first layer.
9. **Q6. Which data augmentations do you use for vision, and what goes wrong…** Standard ones: random crops and shifts, color jitter, blur, noise, cutout.
10. **Q8. What is hand-eye calibration, and why does it matter for a…** It finds the fixed transform between the camera and the robot: camera-to-gripper for a wrist camera, camera-to-base for a fixed camera. `A·X = X·B`
11. **Q9. How does stereo depth work?** Two cameras a known distance apart (the baseline) see the same point at slightly different horizontal positions. `Z = f·B / d`
12. **Q10. How does feature matching work (SIFT, ORB), and what does RANSAC add?** Detect distinctive keypoints (corners, blobs), describe the patch around each with a vector (SIFT: float, ORB: binary and fast), and match descriptors between images by nearest neighbor with a ratio test.
13. **Q11. How would you estimate an object's 6D pose for grasping or insertion?** From an image: detect 2D keypoints of a known model and solve PnP for rotation and translation.
14. **Q13. What is SLAM, and what is loop closure?** SLAM builds a map while estimating the robot's pose in it.
15. **Q14. RGB vs depth vs point clouds for a precision-assembly policy?** RGB carries texture and semantics (which part, which label) and has the biggest sim-to-real gap.
16. **Q16. How do you make a vision system robust to lighting changes on a…** Control what you can (enclosures, diffuse lights, polarizers for shiny metal), then make the model robust: augment brightness, contrast, and color; collect data across shifts and seasons; normalize inputs; prefer depth or active illumination where appearance swings.

## Sources

Question selection and frequency: [Skild AI interview guide (techinterview.org)](https://www.techinterview.org/post/3233477142/skild-ai-interview-guide/) · [Interviewing at Figure, 1X, Boston Dynamics, 2026 (techinterview.org)](https://www.techinterview.org/post/3233475397/interviewing-ai-robotics-companies-2026-figure-1x-boston-dynamics/) · [Top ML interview questions (Exponent)](https://www.tryexponent.com/blog/top-machine-learning-interview-questions) · [Top deep learning interview questions (Exponent)](https://www.tryexponent.com/blog/top-deep-learning-interview-questions) · [NVIDIA ML engineer loop (interview101)](https://www.interview101.com/interviews/nvidia/machine-learning-engineer) · [Waymo interview process (Exponent)](https://www.tryexponent.com/blog/waymo-interview-process) · [RL engineer questions (index.dev)](https://www.index.dev/interview-questions/reinforcement-learning-engineer) · [MLOps interview questions (DataCamp)](https://www.datacamp.com/blog/mlops-interview-questions) · [40 robotics interview questions (MentorCruise)](https://mentorcruise.com/questions/robotics/) · [40 computer vision interview questions (MentorCruise)](https://mentorcruise.com/questions/computervision/) · [25 robotics engineer questions (Final Round AI)](https://www.finalroundai.com/blog/robotics-engineer-interview-questions) · [ML robotics interview prep (GitHub)](https://github.com/BarisYazici/ml_robotics_interview_prep) · [VLA robot data survey (Label Studio)](https://labelstud.io/blog/vla-robot-data-problem/). Answers are standard textbook material (e.g. Hartley & Zisserman for multi-view geometry; Goodfellow et al. for deep learning), tied to this role where relevant.
