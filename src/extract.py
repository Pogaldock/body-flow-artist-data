"""Measure tattoo stroke directions in photos and express them on the DensePose body charts.

For every photo: DensePose gives each body pixel a part label I (1-24) and chart coordinates U, V.
Tattoo ink is found as skin that is clearly darker than the skin around it. At ink edges the
structure tensor gives the local stroke direction in the image; the chart Jacobian (how U, V change
from pixel to pixel) carries that direction onto the body chart. Only these numbers leave the
runner: part, U, V, chart direction, weight. No photos are stored.

Usage: python extract.py --shard K --shards N --n-images M --out out/
"""
import argparse, io, json, os, random, sys, time, urllib.request

import cv2
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
import tatmask
import numpy as np
import torch
from PIL import Image, ImageOps

from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from densepose import add_densepose_config
from densepose.vis.extractor import DensePoseResultExtractor

DATASET = "rlaope/tatvton-tattoo-raw"
CFG = "detectron2/projects/DensePose/configs/densepose_rcnn_R_50_FPN_s1x.yaml"
WEIGHTS = "https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl"
MAX_SIDE = 960
STRIDE = 6          # sample every 6th pixel
EDGE_BAND = 12      # ignore this many pixels inside the body outline (the silhouette edge is not ink)
JAC_STEP = 3        # pixels between neighbours for the chart Jacobian
GD = "models/gdino"; SAM = "models/sam"
LINE_LO, LINE_HI = 0.015, 0.05
INK_LO, INK_HI = 0.06, 0.15      # how much darker than the local skin the nearby ink must be   # ridge strength (luminance curvature x scale^2)
EDGE_LO, EDGE_HI = 0.08, 0.30    # smoothed Sobel gradient energy
HEAD_PARTS = (23, 24)  # DensePose head charts: faces are excluded (eyes and brows are not ink)


def list_images():
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{DATASET}") as r:
        info = json.load(r)
    files = sorted(s["rfilename"] for s in info["siblings"] if s["rfilename"].startswith("images/"))
    random.Random(1234).shuffle(files)
    return files


def fetch(name):
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/main/{name}"
    with urllib.request.urlopen(url, timeout=60) as r:
        img = Image.open(io.BytesIO(r.read()))
    img = ImageOps.exif_transpose(img).convert("RGB")
    s = MAX_SIDE / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return np.asarray(img)


def predictor():
    cfg = get_cfg()
    add_densepose_config(cfg)
    cfg.merge_from_file(CFG)
    cfg.MODEL.WEIGHTS = WEIGHTS
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7
    cfg.freeze()
    return DefaultPredictor(cfg)


def iuv_maps(pred, rgb):
    """Full-image part label I and chart coordinates U, V (largest-score person wins where boxes overlap)."""
    h, w = rgb.shape[:2]
    out = pred(rgb[:, :, ::-1])["instances"]
    I = np.zeros((h, w), np.uint8); U = np.zeros((h, w), np.float32); V = np.zeros((h, w), np.float32)
    if len(out) == 0:
        return I, U, V, 0
    results, boxes = DensePoseResultExtractor()(out)
    order = np.argsort(out.scores.numpy())  # paint low score first, high score last
    for k in order:
        r = results[k]; x, y, bw, bh = [int(round(float(v))) for v in boxes[k]]
        lab = r.labels.numpy().astype(np.uint8); uv = r.uv.numpy()
        lh, lw = lab.shape
        x1, y1 = min(w, x + lw), min(h, y + lh)
        if x1 <= x or y1 <= y:
            continue
        sub = lab[: y1 - y, : x1 - x]; m = sub > 0
        I[y:y1, x:x1][m] = sub[m]
        U[y:y1, x:x1][m] = uv[0, : y1 - y, : x1 - x][m]
        V[y:y1, x:x1][m] = uv[1, : y1 - y, : x1 - x][m]
    return I, U, V, len(out)


def strokes(rgb, I, tmask):
    """Stroke direction (radians, image coords, y down) and weight, inside the tattoo mask only.
    Thin dark lines: multi-scale Hessian ridge filter (dark on both sides), direction along the line.
    Outlines of solid fills: coherent structure-tensor edges. The stronger of the two wins per pixel."""
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    body = (I > 0) & ~np.isin(I, HEAD_PARTS)
    inner = cv2.erode(body.astype(np.uint8), np.ones((2 * EDGE_BAND + 1, 2 * EDGE_BAND + 1), np.uint8)) > 0
    # keep the tattoo's own outline: grow the mask a little before intersecting
    gate = (cv2.dilate((tmask > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & inner
    if not gate.any():
        return np.zeros_like(L), np.zeros_like(L), gate
    best = np.zeros_like(L); th_line = np.zeros_like(L)
    for sg in (1.0, 1.8, 3.0):
        H = hessian_matrix(L, sigma=sg, order="rc", use_gaussian_derivatives=True)
        l1, l2 = hessian_matrix_eigvals(H); hrr, hrc, hcc = H
        r = (sg * sg) * np.clip(l1, 0, None) * np.clip(1 - np.abs(l2) / (np.abs(l1) + 1e-9), 0, 1)
        across = 0.5 * np.arctan2(2 * hrc, hcc - hrr)      # direction of the largest curvature (x = column)
        upd = r > best; best = np.where(upd, r, best); th_line = np.where(upd, across + np.pi / 2, th_line)
    # absolute contrast: a line must be clearly darker than its surroundings, whatever the photo
    line = np.clip((best - LINE_LO) / (LINE_HI - LINE_LO), 0, 1)
    Ls = cv2.GaussianBlur(L, (0, 0), 1.2)
    gx = cv2.Sobel(Ls, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2.5); jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2.5); jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2.5)
    tr = jxx + jyy + 1e-9; coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / tr; en = np.sqrt(tr)
    th_edge = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2
    edge = coh * np.clip((en - EDGE_LO) / (EDGE_HI - EDGE_LO), 0, 1)
    theta = np.where(line >= edge, th_line, th_edge)
    # ink check: some pixel within 2 px must be clearly darker than the skin around it (ink, not hair or skin texture)
    L8 = (L * 255).astype(np.uint8)
    ref = cv2.medianBlur(L8, 31).astype(np.float32) / 255
    darkest = cv2.erode(L, np.ones((5, 5), np.uint8))
    inky = np.clip(((ref - darkest) - INK_LO) / (INK_HI - INK_LO), 0, 1)
    w = np.maximum(line, 0.8 * edge) * inky * gate
    return theta.astype(np.float32), w.astype(np.float32), gate


def samples(I, U, V, theta, w):
    h, wd = I.shape; s = JAC_STEP
    ys, xs = np.mgrid[s: h - s: STRIDE, s: wd - s: STRIDE]
    ys = ys.ravel(); xs = xs.ravel()
    lab = I[ys, xs]
    keep = (lab > 0) & (w[ys, xs] > 0.25)
    # neighbours must lie on the same chart for a valid Jacobian
    for dy, dx in ((0, s), (0, -s), (s, 0), (-s, 0)):
        keep &= I[ys + dy, xs + dx] == lab
    ys, xs, lab = ys[keep], xs[keep], lab[keep]
    dudx = (U[ys, xs + s] - U[ys, xs - s]) / (2 * s); dvdx = (V[ys, xs + s] - V[ys, xs - s]) / (2 * s)
    dudy = (U[ys + s, xs] - U[ys - s, xs]) / (2 * s); dvdy = (V[ys + s, xs] - V[ys - s, xs]) / (2 * s)
    t = theta[ys, xs]; tx, ty = np.cos(t), np.sin(t)
    du = dudx * tx + dudy * ty; dv = dvdx * tx + dvdy * ty
    # also keep the Jacobian's own conditioning so badly stretched charts can be filtered later
    det = np.abs(dudx * dvdy - dudy * dvdx)
    good = det > 1e-7
    return dict(I=lab[good], U=U[ys, xs][good], V=V[ys, xs][good], du=du[good], dv=dv[good],
                w=w[ys, xs][good], det=det[good], x=xs[good], y=ys[good], t=t[good],
                J=np.stack([dudx, dudy, dvdx, dvdy], 1)[good])


def debug_png(path, rgb, I, ink, smp):
    ink = ink.astype(bool)
    vis = (rgb * 0.55).astype(np.uint8).copy()
    vis[I > 0] = (vis[I > 0] * 0.6 + np.array([40, 40, 90]) * 0.4).astype(np.uint8)
    vis[ink] = (vis[ink] * 0.5 + np.array([0, 120, 0]) * 0.5).astype(np.uint8)   # green tint = tattoo mask used
    sel = np.random.default_rng(0).permutation(len(smp["x"]))[:2500]
    for k in sel:
        x, y = int(smp["x"][k]), int(smp["y"][k])
        dx, dy = 5 * np.cos(smp["t"][k]), 5 * np.sin(smp["t"][k])
        cv2.line(vis, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), (0, 255, 255), 1)
    cv2.imwrite(path, vis[:, :, ::-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--n-images", type=int, default=400); ap.add_argument("--out", default="out")
    ap.add_argument("--debug", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 2)
    files = list_images()[: a.n_images][a.shard:: a.shards]
    pred = predictor()
    cols = {k: [] for k in ("I", "U", "V", "du", "dv", "w", "det", "img", "t", "J")}
    stats = []
    t0 = time.time()
    for n, f in enumerate(files):
        try:
            rgb = fetch(f)
            I, U, V, npers = iuv_maps(pred, rgb)
            if not (I > 0).any():
                stats.append(dict(file=f, persons=npers, body=0, ink=0, samples=0)); continue
            tm, boxes, _ = tatmask.tattoo_mask(Image.fromarray(rgb), GD, SAM)
            theta, w, ink = strokes(rgb, I, tm)
            smp = samples(I, U, V, theta, w)
            for k in ("I", "U", "V", "du", "dv", "w", "det", "t", "J"):
                cols[k].append(smp[k])
            cols["img"].append(np.full(len(smp["I"]), n + a.shard * 100000, np.int32))
            parts = np.bincount(I.ravel(), minlength=25)[1:]
            stats.append(dict(file=f, persons=npers, body=int((I > 0).sum()), ink=int(ink.sum()), samples=int(len(smp["I"])), parts=parts.tolist()))
            if n < a.debug:
                debug_png(os.path.join(a.out, f"debug_{a.shard}_{n}.jpg"), rgb, I, ink, smp)
        except Exception as e:  # one bad image must not end the shard
            stats.append(dict(file=f, error=repr(e)[:200]))
        if n % 10 == 0:
            print(f"shard {a.shard}: {n + 1}/{len(files)} images, {time.time() - t0:.0f}s", flush=True)
    cat = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    np.savez_compressed(os.path.join(a.out, f"shard_{a.shard}.npz"),
                        I=cat["I"].astype(np.uint8), U=cat["U"].astype(np.float16), V=cat["V"].astype(np.float16),
                        w=cat["w"].astype(np.float16), img=cat["img"].astype(np.int32),
                        t=cat["t"].astype(np.float16), J=(cat["J"].astype(np.float32).reshape(-1, 4) * 100).astype(np.float16))
    json.dump(stats, open(os.path.join(a.out, f"stats_{a.shard}.json"), "w"))
    print("done", len(files), "images,", len(cat["I"]), "samples,", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
