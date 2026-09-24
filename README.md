# AdaptiveIP

AdaptiveIP is a lightweight wrapper (40-140k parameters) over dense-prediction models (e.g. dpeth, segmentation)
that skips unncessary redudant frames from being computed by the model without modifying the model's weights.


https://github.com/user-attachments/assets/995c6f68-381d-4bfb-9377-df61fb922f3c
> AdaptiveIP runs 70% of the frames achieving 0.571 MSE | fixed every-2: 10.257 MSE | dither (70% of frames): 9.546 MSE

