import time

import maxflow
import numpy as np
import cv2
from sklearn.mixture import GaussianMixture


K = 5

REG_COVAR = 1.0       # 协方差对角线下限。抬到 1.0 让「最小特征值」成为模型自身的约束，
                      # 塌缩被结构性阻止；又因为每轮 EM 迭代的是同一个目标函数，能量保持单调

def get_beta(img):
    """ 计算β：对比度敏感参数 """
    dx = np.diff(img, axis=1)
    dy = np.diff(img, axis=0)
    diff = np.concatenate([dx.reshape(-1, 3), dy.reshape(-1, 3)], axis=0)
    mean_sq = np.mean(np.sum(diff ** 2, axis=1))

    if mean_sq == 0:
        return 1e-6

    beta = 1.0 / (2.0 * mean_sq)

    return beta


def get_trimap(img, rect, fg_rects=None):
    """ 根据矩形区域生成三值图 """
    h, w = img.shape[:2]
    trimap = np.full((h, w), 0, dtype=np.uint8)  # 默认背景

    # 框选区域设为未知
    x, y, w_, h_ = rect
    x1 = max(0, min(x, w-1))
    y1 = max(0, min(y, h-1))
    x2 = max(0, min(x + w_, w))
    y2 = max(0, min(y + h_, h))
    trimap[y1:y2, x1:x2] = 2

    if fg_rects is None:
        fg_rects = []
    elif isinstance(fg_rects[0], (tuple, list)):
        fg_rects = list(fg_rects)
    else:
        fg_rects = [fg_rects]

    # 确定前景矩形
    for r in fg_rects:
        if r is None or any(v is None for v in r):
            continue
        fx, fy, fw, fh = r
        fx1 = max(x1, min(fx, w-1))
        fy1 = max(y1, min(fy, h-1))
        fx2 = min(x2, max(fx + fw, 0))
        fy2 = min(y2, max(fy + fh, 0))
        if fx2 > fx1 and fy2 > fy1:
            trimap[fy1:fy2, fx1:fx2] = 1

    return trimap


def build_gmm(pixels, K=5, prev=None):
    """ 使用高斯混合模型拟合像素分布 """
    pixels = np.asarray(pixels, dtype=np.float64)
    if len(pixels) < K:
        K = max(1, len(pixels))
    common = dict(covariance_type='full', reg_covar=REG_COVAR, random_state=0)

    gmm = None
    if prev is not None and prev.n_components == K:
        try:
            gmm = GaussianMixture(n_components=K, max_iter=20, tol=1e-4,
                                  weights_init=prev.weights_,
                                  means_init=prev.means_,
                                  precisions_init=prev.precisions_,
                                  **common)
            gmm.fit(pixels)
        except Exception:
            gmm = None  # 上一轮参数退化到无法分解时退回冷启动

    if gmm is None:
        gmm = GaussianMixture(n_components=K, max_iter=50, **common)
        gmm.fit(pixels)

    return gmm


def get_gmm_prob(gmm, pixels):
    """ 计算像素属于GMM的概率 """
    log_prob = -gmm.score_samples(pixels)
    return log_prob


def get_U(img, gmm_fg, gmm_bg):
    """ 计算数据项U：GMM负对数似然 """
    h, w, _ = img.shape
    pixels = img.reshape(-1, 3)
    U_fg = get_gmm_prob(gmm_fg, pixels).reshape(h, w)
    U_bg = get_gmm_prob(gmm_bg, pixels).reshape(h, w)
    return U_fg, U_bg


def get_V(alpha, img, beta, gamma=50.0, connectivity=8):
    """ 计算平滑项V：像素间的相似性 """
    h, w, _ = img.shape
    V = 0.0
    s = 1.0 / np.sqrt(2.0)

    # 水平、垂直
    for y in range(h):
        for x in range(w):
            if (x < w - 1) and (alpha[y, x] != alpha[y, x + 1]):
                diff = img[y, x] - img[y, x + 1]
                V += gamma * np.exp(-beta * np.sum(diff ** 2))
            if (y < h - 1) and (alpha[y, x] != alpha[y + 1, x]):
                diff = img[y, x] - img[y + 1, x]
                V += gamma * np.exp(-beta * np.sum(diff ** 2))

    # 对角线
    if connectivity == 8:
        for y in range(h):
            for x in range(w):
                # 右下
                if (x + 1 < w) and (y + 1 < h) and \
                    (alpha[y, x] != alpha[y + 1, x + 1]):
                    diff = img[y, x] - img[y + 1, x + 1]
                    V += gamma * np.exp(-beta * np.sum(diff ** 2)) * s
                # 左下
                if (x >= 1) and (y + 1 < h) and \
                    (alpha[y, x] != alpha[y + 1, x - 1]):
                    diff = img[y, x] - img[y + 1, x - 1]
                    V += gamma * np.exp(-beta * np.sum(diff ** 2)) * s
                # 右上
                if (x + 1 < w) and (y >= 1) and \
                    (alpha[y, x] != alpha[y - 1, x + 1]):
                    diff = img[y, x] - img[y - 1, x + 1]
                    V += gamma * np.exp(-beta * np.sum(diff ** 2)) * s
                # 左上
                if (x >= 1) and (y >= 1) and \
                    (alpha[y, x] != alpha[y - 1, x - 1]):
                    diff = img[y, x] - img[y - 1, x - 1]
                    V += gamma * np.exp(-beta * np.sum(diff ** 2)) * s

    return V


def neighbor_slices(h, w, dy, dx):
    """ 返回 (y,x) 与其 (dy,dx) 偏移邻居的配对切片 """
    ya = slice(max(0, -dy), h - max(0, dy))
    yb = slice(max(0, dy), h - max(0, -dy))
    xa = slice(max(0, -dx), w - max(0, dx))
    xb = slice(max(0, dx), w - max(0, -dx))
    return (ya, xa), (yb, xb)


def build_graph(img, trimap, U_fg, U_bg, beta, gamma=50.0):
    """ 建图（向量化）"""
    h, w, _ = img.shape
    num_pixels = h * w
    graph = maxflow.Graph[float](num_pixels, num_pixels * 8)
    nodes = graph.add_grid_nodes((h, w))

    s = 1.0 / np.sqrt(2.0)

    # 数据项 t-link
    src_cap = np.zeros((h, w), dtype=np.float64)   # source 侧容量
    snk_cap = np.zeros((h, w), dtype=np.float64)   # sink 侧容量

    is_bg = (trimap == 0)
    is_fg = (trimap == 1)
    is_unknown = (trimap == 2)

    # 框外强制归 sink 侧；trimap==1 强制归 source 侧；待定像素按 U 装容量
    snk_cap[is_bg] = 1e9
    src_cap[is_fg] = 1e9
    src_cap[is_unknown] = U_bg[is_unknown]     # 归 source(前景) 付 U_fg
    snk_cap[is_unknown] = U_fg[is_unknown]     # 归 sink(背景) 付 U_bg

    graph.add_grid_tedges(nodes, src_cap, snk_cap)

    # 平滑项 n-link
    directions = (
        ((0, 1), 1.0), ((1, 0), 1.0),        # 水平、垂直
        ((1, 1), s), ((1, -1), s),           # 右下、左下
        ((-1, 1), s), ((-1, -1), s),         # 右上、左上
    )
    for (dy, dx), scale in directions:
        sa, sb = neighbor_slices(h, w, dy, dx)
        diff = img[sa] - img[sb]
        sq = np.sum(diff * diff, axis=2).astype(np.float64)
        weight = (gamma * np.exp(-beta * sq) * scale).ravel()
        graph.add_edges(nodes[sa].ravel(), nodes[sb].ravel(), weight, weight)

    return graph, nodes


def get_label(graph, nodes, shape):
    graph.maxflow()
    # get_segment 对 sink 侧返回 1，而 sink 侧即背景，故 1 直接表示背景、0 表示前景
    seg = graph.get_grid_segments(nodes).astype(np.uint8)
    return seg.reshape(shape)


def grabcut_iteration(img, trimap, fg_gmm, bg_gmm, beta, gamma=50.0):
    """ 迭代一次 """
    h, w, _ = img.shape

    # 1.算 U
    U_fg, U_bg = get_U(img, fg_gmm, bg_gmm)

    # 2.建图
    graph, nodes = build_graph(img, trimap, U_fg, U_bg, beta, gamma)

    # 3.最小切
    new_alpha = get_label(graph, nodes, (h, w))

    # 4.更新 T_U
    alpha = np.ones((h, w), dtype=np.uint8)       # 默认背景
    alpha[trimap == 1] = 0                        # 确定前景
    alpha[trimap == 2] = new_alpha[trimap == 2]   # 未知区域取割结果

    # 5.重新学 GMM
    fg_pixels = img[alpha == 0].reshape(-1, 3)
    bg_pixels = img[alpha == 1].reshape(-1, 3)
    K_fg, K_bg = fg_gmm.n_components, bg_gmm.n_components
    if len(fg_pixels) >= K_fg:
        fg_gmm = build_gmm(fg_pixels, K_fg, prev=fg_gmm)
    if len(bg_pixels) >= K_bg:
        bg_gmm = build_gmm(bg_pixels, K_bg, prev=bg_gmm)

    # 6.算能量函数
    U_fg, U_bg = get_U(img, fg_gmm, bg_gmm)
    U = np.where(alpha == 0, U_fg, U_bg)[trimap != 0].sum()
    V = get_V(alpha, img, beta, gamma)
    energy = U + V

    return alpha, fg_gmm, bg_gmm, energy

def remove_small_regions(alpha, min_area=300):
    """ 去掉面积小于 min_area 的孤立前景块，返回新的 alpha（0=前景、1=背景） """
    fg = (alpha == 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    for i in range(1, n):                      # 0 号是背景分量，跳过
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            fg[lab == i] = 0                   # 小块并回背景
    return (1 - fg).astype(np.uint8)


def grabcut(img, rect, fg_rects=None, K=5, gamma=50.0, max_iter=10, tol=1e-5, scale=1.0,
            on_iter=None, min_area=300):
    """ 主循环 """
    h, w, _ = img.shape
    t_start = time.time()
    trimap_full = get_trimap(img, rect, fg_rects)   # 原尺寸三值图，用于回填与返回

    def to_full(a):
        """ 映射回原图 """
        if scale >= 1.0:
            return a
        big = cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST)
        big[trimap_full == 0] = 1        # 框外仍强制背景
        big[trimap_full == 1] = 0        # 确定前景仍强制前景
        return big

    # 1.降采样
    if scale < 1.0:
        hw = max(2, int(round(h * scale)))
        ww = max(2, int(round(w * scale)))
        sx, sy = ww / float(w), hw / float(h)

        def map_rect(r):
            x, y, rw, rh = r
            return (int(round(x * sx)), int(round(y * sy)),
                    max(1, int(round(rw * sx))), max(1, int(round(rh * sy))))

        work_img = cv2.resize(img, (ww, hw), interpolation=cv2.INTER_AREA)
        work_rect = map_rect(rect)
        work_fg = None if fg_rects is None else [map_rect(r) for r in fg_rects]
        print(f"降采样：{w}x{h} -> {ww}x{hw}")
    else:
        work_img, work_rect, work_fg = img, rect, fg_rects

    # 2.初始化
    trimap = get_trimap(work_img, work_rect, work_fg)
    beta = get_beta(work_img)
    bg_pixels = work_img[trimap == 0].reshape(-1, 3)
    fg_pixels = work_img[trimap != 0].reshape(-1, 3)
    bg_gmm = build_gmm(bg_pixels, K)
    fg_gmm = build_gmm(fg_pixels, K)
    print(f"初始 K(fg/bg) = {fg_gmm.n_components}/{bg_gmm.n_components}，"
          f"未知像素 {int((trimap == 2).sum())}，beta = {beta:.6g}")

    # 3.迭代
    prev_energy = None
    prev_alpha = None
    prev_k = (fg_gmm.n_components, bg_gmm.n_components)
    alpha = None
    n_iter = 0
    for iter in range(max_iter):
        t0 = time.time()
        alpha, fg_gmm, bg_gmm, energy = grabcut_iteration(work_img, trimap, fg_gmm, bg_gmm, beta, gamma)
        n_iter = iter + 1
        print(f"iter {iter:02d}, energy = {energy:.2f}, "
              f"K(fg/bg) = {fg_gmm.n_components}/{bg_gmm.n_components}")

        k_now = (fg_gmm.n_components, bg_gmm.n_components)
        if k_now != prev_k:
            print(f"   └─ 调整K：fg {prev_k[0]} -> {k_now[0]}，bg {prev_k[1]} -> {k_now[1]}")
            prev_k = k_now

        if on_iter is not None:
            on_iter(iter, to_full(alpha))

        if prev_alpha is not None:
            changed = int((alpha != prev_alpha).sum())
            rel = abs(prev_energy - energy) / max(1.0, abs(prev_energy))
            print(f"      alpha 变化 {changed} 像素，能量相对变化 {rel:.2e}")
            if changed == 0 or rel < tol:
                break
        prev_alpha = alpha.copy()
        prev_energy = energy

    # 4.映射回原图
    alpha = to_full(alpha)
    if scale < 1.0:
        trimap = trimap_full

    # 5.去噪
    if min_area > 0:
        n_before = cv2.connectedComponents((alpha == 0).astype(np.uint8), 8)[0] - 1
        alpha = remove_small_regions(alpha, min_area)
        n_after = cv2.connectedComponents((alpha == 0).astype(np.uint8), 8)[0] - 1
        alpha[trimap_full == 1] = 0
        alpha[trimap_full == 0] = 1

    return alpha, trimap