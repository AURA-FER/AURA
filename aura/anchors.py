import numpy as np
import torch

from .constants import MESH_FIVE_POINTS


def similarity_transform(source, target):
    source, target = np.asarray(source, np.float64), np.asarray(target, np.float64)
    source_mean, target_mean = source.mean(0), target.mean(0)
    source_centred, target_centred = source - source_mean, target - target_mean
    u, singular, vt = np.linalg.svd(target_centred.T @ source_centred / len(source))
    sign = np.array([1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    rotation = u @ np.diag(sign) @ vt
    scale = (singular * sign).sum() / source_centred.var(0).sum()
    translation = target_mean - scale * rotation @ source_mean
    return np.concatenate([scale * rotation, translation[:, None]], axis=1)


def apply_transform(matrix, points):
    return points @ matrix[:, :2].T + matrix[:, 2]


def mesh_five_points(mesh):
    return np.stack([mesh[index].mean(0) for index in MESH_FIVE_POINTS])


def anchor_maps(points, sigma, height, width):
    points = points.clamp(0.0, 1.0)
    ys = (torch.arange(height, device=points.device, dtype=points.dtype) + 0.5) / height
    xs = (torch.arange(width, device=points.device, dtype=points.dtype) + 0.5) / width
    dx = (xs - points[..., 0:1]) / sigma[:, None, None, 0:1]
    dy = (ys - points[..., 1:2]) / sigma[:, None, None, 1:2]
    exponent = -(dy[..., :, None] ** 2 + dx[..., None, :] ** 2) / 2
    maps = exponent.exp().sum(2).flatten(2)
    return maps / maps.sum(-1, keepdim=True).clamp(min=1e-12)
