# visualization_spde.py
import os
import numpy as np
import matplotlib.pyplot as plt

def plot_triplet(a, u_true, u_pred, title="", save_path=None):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    im0 = axs[0].imshow(np.log(a + 1e-12), origin="lower")
    axs[0].set_title("log(a)")
    plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)

    im1 = axs[1].imshow(u_true, origin="lower")
    axs[1].set_title("FVM / FiPy")
    plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

    im2 = axs[2].imshow(u_pred, origin="lower")
    axs[2].set_title("NN prediction")
    plt.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=160)
        plt.close(fig)
    else:
        plt.show()

def plot_hist(relL2, r2, save_dir="results_spde"):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure()
    plt.hist(relL2, bins=50, alpha=0.8, density=True, label="Rel L2")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "hist_relL2.png"), dpi=160)
    plt.close()

    plt.figure()
    plt.hist(r2, bins=50, alpha=0.8, density=True, label="R2")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "hist_R2.png"), dpi=160)
    plt.close()
