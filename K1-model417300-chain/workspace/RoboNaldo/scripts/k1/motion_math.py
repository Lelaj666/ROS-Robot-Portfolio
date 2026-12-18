"""Pure numerical helpers shared by retargeting and Isaac reference baking."""


def angular_velocity(quaternions, fps):
    import numpy as np

    before = np.maximum(np.arange(len(quaternions)) - 1, 0)
    after = np.minimum(np.arange(len(quaternions)) + 1, len(quaternions) - 1)
    a, b = quaternions[after].astype(float), quaternions[before].astype(float)
    b[..., 1:] *= -1
    w = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(axis=-1, keepdims=True)
    xyz = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])
    xyz = np.where(w < 0, -xyz, xyz)
    w = np.abs(w)
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    scale = np.divide(2 * np.arctan2(norm, w), norm, out=np.full_like(norm, 2), where=norm > 1e-9)
    return (xyz * scale * (fps / (after - before))[:, None, None]).astype(np.float32)
