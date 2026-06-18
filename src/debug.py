import torch
import numpy as np
import matplotlib.pyplot as plt
from fourier import synthesize_physical_moire, fft2

def test_moire_generation(frequency_domain=False):
    size = 512
    x = np.linspace(-size/2, size/2, size)
    y = np.linspace(-size/2, size/2, size)
    X, Y = np.meshgrid(x, y)
    radius = np.sqrt(X**2 + Y**2)

    fresnel_2d = (np.sin(0.08 * radius**2) + 1) / 2
    fresnel_tensor = torch.from_numpy(fresnel_2d).float()

    img = fresnel_tensor.unsqueeze(0).repeat(3, 1, 1)
    original_image = img.unsqueeze(0)

    processed_np = original_image.permute(0, 2, 3, 1).squeeze(0).numpy()
    img_with_moire = synthesize_physical_moire(processed_np).unsqueeze(0)

    fig, ax = plt.subplots(1, 2, figsize=(14, 7))

    img1 = original_image.squeeze(0).permute(1, 2, 0)
    img2 = img_with_moire.squeeze(0).permute(1, 2, 0)

    if frequency_domain:
        img1 = torch.log1p(torch.abs(fft2(img1))).squeeze(0).numpy()
        img2 = torch.log1p(torch.abs(fft2(img2))).squeeze(0).numpy()

        img1 = (img1 - img1.min()) / (img1.max() - img1.min() + 1e-8)
        img2 = (img2 - img2.min()) / (img2.max() - img2.min() + 1e-8)

    ax[0].imshow(img1)
    ax[0].set_title("Image 1 (Fresnel Target)")
    ax[0].axis('off')

    ax[1].imshow(img2)
    ax[1].set_title("Image 2 (Synthesized Moire)")
    ax[1].axis('off')

    plt.tight_layout()
    plt.show()
