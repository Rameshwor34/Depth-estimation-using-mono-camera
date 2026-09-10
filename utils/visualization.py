import matplotlib.pyplot as plt

def show_prediction(rgb, gt_depth, pred_depth, title=""):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(rgb)
    axs[0].set_title("RGB")
    axs[0].axis("off")

    im1 = axs[1].imshow(gt_depth, cmap="plasma")
    axs[1].set_title("Ground Truth Depth")
    axs[1].axis("off")
    plt.colorbar(im1, ax=axs[1], fraction=0.046)

    im2 = axs[2].imshow(pred_depth, cmap="plasma")
    axs[2].set_title("Predicted Depth")
    axs[2].axis("off")
    plt.colorbar(im2, ax=axs[2], fraction=0.046)

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()