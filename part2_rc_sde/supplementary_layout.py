"""Shared final-page typography and uncropped public-data exports for S1/S2."""
from matplotlib.text import Text
from matplotlib import pyplot as plt


def heading(fig, label):
    fig.text(.09, .984, label, va="top", ha="left", fontsize=10, fontweight="bold")


def save_supplement(fig, stem):
    for text in fig.findobj(Text):
        if text.get_text():
            text.set_fontsize(max(9, text.get_fontsize()))
    for ax in fig.axes:
        ax.tick_params(axis="both", labelsize=9)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
        ax.title.set_fontsize(9)
        for text in ax.texts:
            if text.get_text() in tuple("abcdefghi"):
                text.set_position((-.14, 1.01))
                text.set_fontsize(10)
        ax.xaxis.get_offset_text().set_fontsize(9)
        ax.yaxis.get_offset_text().set_fontsize(9)
    fig.canvas.draw()
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Creator": "Python/matplotlib; frozen curve arrays",
                "CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
