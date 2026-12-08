import maxflow
import numpy as np


def get_beta(img):
    """ 计算β：对比度敏感参数 """
    dx = np.diff(img, axis=1)
    dy = np.diff(img, axis=0)
    diff = np.concatenate([dx.ravel(), dy.ravel()])
    mean_sq = np.mean(diff ** 2)

    if mean_sq == 0:
        return 1e-6

    beta = 1.0 / (2.0 * mean_sq)

    return beta


def get_trimap(img, rect):
    """ 根据矩形区域生成三值图 """
    h, w = img.shape
    trimap = np.full((h, w), 2, dtype=np.uint8)  # 默认未知
    x, y, w_, h_ = rect

    # 裁剪
    x1 = max(0, min(x, w-1))
    y1 = max(0, min(y, h-1))
    x2 = max(0, min(x + w_, w))
    y2 = max(0, min(y + h_, h))

    trimap[:, :] = 0
    trimap[y1:y2, x1:x2] = 2

    # 矩形中心区域设为确定前景
    cx1 = x1 + (x2 - x1) // 5
    cy1 = y1 + (y2 - y1) // 5
    cx2 = x2 - (x2 - x1) // 5
    cy2 = y2 - (y2 - y1) // 5
    if cx2 > cx1 and cy2 > cy1:
        trimap[cy1:cy2, cx1:cx2] = 1

    return trimap


def build_histogram(img, trimap, num_bins=256):
    """ 构建前景和背景的直方图 """
    # 提取前景和背景像素
    fore_pixels = img[trimap == 1]
    back_pixels = img[trimap == 0]

    # 计算前景和背景的直方图
    fg_hist, _ = np.histogram(fore_pixels, bins=num_bins, range=(0, 256))
    bg_hist, _ = np.histogram(back_pixels, bins=num_bins, range=(0, 256))

    # 归一化
    fg_hist = fg_hist.astype(np.float64) + 1e-6
    bg_hist = bg_hist.astype(np.float64) + 1e-6
    fg_hist /= np.sum(fg_hist)
    bg_hist /= np.sum(bg_hist)

    return fg_hist, bg_hist


def get_u(histogram, pixels_val):
    """ 计算数据项能量u：灰度值在直方图里概率的负对数 """
    idx = np.clip(pixels_val.astype(np.int32), 0, len(histogram)-1)
    u = -np.log(histogram[idx] + 1e-6)
    return u


def build_graph(img, trimap, fg_hist, bg_hist, beta, gamma=50.0):
    h, w = img.shape
    num_pixels = h * w
    graph = maxflow.Graph[float](num_pixels, num_pixels * 4)    # 4个边估计
    nodes = graph.add_nodes(num_pixels)

    # 预计算每个像素的数据项 U
    U_fg = get_u(fg_hist, img)
    U_bg = get_u(bg_hist, img)

    for y in range(h):
        for x in range(w):
            # 对每个像素
            n = y * w + x

            # 加数据项 U
            if trimap[y, x] == 0:
                graph.add_tedge(nodes[n], 0, 1e9)
            elif trimap[y, x] == 1:
                graph.add_tedge(nodes[n], 1e9, 0)
            else:
                graph.add_tedge(nodes[n], U_bg[y, x], U_fg[y, x])

            # 加平滑项 V
            if x+1 < w:
                m = n+1
                weight = gamma * np.exp(-beta * (img[y, x] - img[y, x + 1]) ** 2)
                graph.add_edge(nodes[n], nodes[m], weight, weight)
            if y+1 < h:
                m = n+w
                weight = gamma * np.exp(-beta * (img[y, x] - img[y + 1, x]) ** 2)
                graph.add_edge(nodes[n], nodes[m], weight, weight)

    return graph, nodes


def get_label(graph, nodes, shape):
    graph.maxflow()
    seg = np.array([graph.get_segment(n) for n in nodes], dtype=np.uint8)
    return seg.reshape(shape)