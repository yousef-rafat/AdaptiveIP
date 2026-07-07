import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from safetensors.torch import load_file
from model import SpectralAttenuationNet
from fourier import fft2, ifft2, to_log_polar, from_log_polar


def setup_model() -> SpectralAttenuationNet:
    model = SpectralAttenuationNet(base_ch=48)
    ckpt_path = os.path.join("..", "model", "mirage.safetensors")
    if os.path.exists(ckpt_path):
        ckpt = load_file(ckpt_path)
        model.load_state_dict(ckpt)
        print("ckpt loaded")
    return model


def inference_image(img_path):
    img = Image.open(img_path)
    img = torch.from_numpy(np.array(img))
    img = img.permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
    model = setup_model()
    img = to_log_polar(fft2(img))
    output = model(img)
    out = ifft2(from_log_polar(output))

    if torch.is_complex(out):
        out = out.real

    plt.imshow(out[0][0].permute(1, 2, 0).numpy())
    plt.axis("off")
    plt.show()
