import matplotlib.pyplot as plt

import GetImg, GrabCut

img = GetImg.get_img("test.jpg")

rect = (500, 0, 600, 712)
trimap = GrabCut.get_trimap(img, rect)

# 算法流程
beta = GrabCut.get_beta(img)
fg_hist, bg_hist = GrabCut.build_histogram(img, trimap)
graph, nodes = GrabCut.build_graph(img, trimap, fg_hist, bg_hist, beta)
result = GrabCut.get_label(graph, nodes, img.shape)

# 抠图
mask = (result == 0)
foreground = img.copy()
foreground[~mask] = 0
background = img.copy()
background[mask] = 0

plt.figure(figsize=(12, 4))
# 原图
plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
# trimap
plt.subplot(1, 3, 2)
plt.imshow(trimap, cmap='gray')
plt.title('Trimap') 
# 分割结果
plt.subplot(1, 3, 3)
plt.imshow(foreground, cmap='gray')
plt.title('Segmentation Result')

plt.tight_layout()
plt.show()