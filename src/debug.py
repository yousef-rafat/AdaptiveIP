import torch
import numpy as np
import matplotlib.pyplot as plt
from fourier import synthesize_physical_moire, fft2

def debug_oracle_visuals(moire_lp, clean_lp, log_excess, content_weight, lp_mask_raw):
    m   = moire_lp[0, 0].mean(dim=0).detach().cpu().numpy()
    c   = clean_lp[0, 0].mean(dim=0).detach().cpu().numpy()
    exc = log_excess[0, 0].mean(dim=0).detach().cpu().numpy()
    cw  = content_weight[0, 0].mean(dim=0).detach().cpu().numpy()
    msk = lp_mask_raw[0, 0, 0].detach().cpu().numpy()

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle("Oracle & Model Debugger", fontsize=16)

    axes[0].imshow(m, cmap='magma'); axes[0].set_title('1. Moiré LP (Input)')
    axes[1].imshow(c, cmap='magma'); axes[1].set_title('2. Clean LP (Target)')
    axes[2].imshow(exc, cmap='magma'); axes[2].set_title('3. Log Excess (Difference)')
    
    # vmin=0, vmax=1 forces the color scale so we see absolute values
    axes[3].imshow(cw, cmap='gray', vmin=0, vmax=1); axes[3].set_title('4. Content Weight (THE TAX)')  # noqa: E702
    axes[4].imshow(msk, cmap='gray', vmin=0, vmax=1); axes[4].set_title('5. Model Output (H_mask)') # noqa: E702

    for ax in axes:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig("oracle_debug.png", dpi=150)
    exit(0) 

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
