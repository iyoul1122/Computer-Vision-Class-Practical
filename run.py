import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import GetImg, GrabCut

# 1.读图
img = GetImg.get_img("test.jpg")
# 2.框选
rect = (150, 540, 700, 950)          # 背景框
fg_rects = (
    (335, 645, 255, 500),            # 确定前景框 1  (x, y, w, h)
    (607, 590, 148, 180),            # 确定前景框 2  (x, y, w, h)
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
BOX_BG = "#ff3b30"    # 红：背景框
BOX_FG = "#1ce64e"    # 绿：前景框

# 3.GrabCut迭代主流程
snaps = []
alpha, trimap = GrabCut.grabcut(
    img, rect, fg_rects, K=5, max_iter=10, tol=1e-5, scale=0.5, min_area=300,
    on_iter=lambda i, a: snaps.append(a.copy()),
)


def save_image(arr, name):
    """ 无坐标轴、无留白，单独存一张 """
    fig = plt.figure(figsize=(7.5, 10))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(arr.astype(np.uint8))
    ax.set_axis_off()
    fig.savefig(os.path.join(OUT_DIR, name), dpi=170, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


# 4.原图 + 所有框
fig = plt.figure(figsize=(7.5, 10))
ax = fig.add_axes((0, 0, 1, 1))
ax.imshow(img.astype(np.uint8))
ax.set_axis_off()
x, y, w_, h_ = rect
ax.add_patch(plt.Rectangle((x, y), w_, h_, edgecolor=BOX_BG, facecolor="none", lw=2.5))
for (fx, fy, fw, fh) in fg_rects:
    ax.add_patch(plt.Rectangle((fx, fy), fw, fh, edgecolor=BOX_FG, facecolor="none", lw=2.5))
fig.savefig(os.path.join(OUT_DIR, "seg_00_input.png"), dpi=170, bbox_inches="tight", pad_inches=0)
plt.close(fig)

# 5.每轮迭代后的分割结果
for i, a in enumerate(snaps, start=1):
    foreground = img.copy()
    foreground[a == 1] = 0            # 背景置黑，只留前景
    save_image(foreground, f"seg_{i:02d}_iter{i - 1:02d}.png")

# 6.去噪后的最终结果
foreground = img.copy()
foreground[alpha == 1] = 0
save_image(foreground, "seg_99_final_denoised.png")

print(f"已保存 {2 + len(snaps)} 张图到 {OUT_DIR}")
