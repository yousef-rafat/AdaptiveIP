# AdaptiveIP

AdaptiveIP is a lightweight wrapper (40-140k parameters) over dense-prediction models (e.g. dpeth, segmentation)
that skips unncessary redudant frames from being computed by the model without modifying the model's weights.


https://github.com/user-attachments/assets/995c6f68-381d-4bfb-9377-df61fb922f3c
> AdaptiveIP runs 70% of the frames achieving 0.571 MSE | fixed every-2: 10.257 MSE | dither (70% of frames): 9.546 MSE

## Results (matched compute)

| Configuration | Frontier median | Max | Single setting wins | Compute saved |
|---|---:|---:|---:|---:|
| EgoLife · DPT-Large | 2.57× | 15.6× | 19/30 | 11% |
| EgoLife · SegFormer-B5 | 2.63× | 4.2× | 25/30 | 21% |
| DAVIS · DPT-Large | 1.26× | 80.6× | 15/36 | 22% |
| DAVIS · SegFormer-B5 | 1.22× | 8.0× | 21/30 | 19% |
| MCL-JCV · DPT-Large | 1.40× | 12.0× | 29/30 | 36% |


## How it works

- A **1.3K-parameter gate** reads per-frame cues (frame difference, FFT
  block-flow, accumulated warp and drift) and outputs a skip-cost score `r_t`.
- **I-frame**: run the core model on the frame if score is below `tau (τ -> [0, 1])` 
- **P-frame**: use the accumulated flow and add the residual mask instead of using the wrapped model
  (~10³× smaller than the backbone).
- **One knob**: τ controls how much error is allowed to exist (compute/quality tradeoff)
- **Structural safety**: a cap over of how many frames to skip (default -> 4)

