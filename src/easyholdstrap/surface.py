"""What hangs together in a surface of triangles, and how large it is."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def sides(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The number of the edge at each side of each face, how many faces share each edge, and which sides run up it.

    The sides are those of the first face, then those of the second and so on. Up is from the lower vertex number.
    """
    start, end = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    _, edge, count = np.unique(np.minimum(start, end) * (faces.max(initial=0) + 1) + np.maximum(start, end),
                               return_inverse=True, return_counts=True)
    return edge, count, start < end


def groups(pairs: np.ndarray, n: int) -> np.ndarray:
    """The number of the group that each of ``n`` things is in, if these ``pairs`` of them hang together."""
    links = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(links, directed=False)[1]


def pieces(faces: np.ndarray) -> np.ndarray:
    """The number of the piece that each face is in. A piece hangs together over vertices."""
    if not len(faces):
        return faces[:, 0]
    return groups(np.vstack([faces[:, :2], faces[:, 1:]]), faces.max() + 1)[faces[:, 0]]


def areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = vertices[faces].transpose(1, 0, 2)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


def volumes(vertices: np.ndarray, faces: np.ndarray, group: np.ndarray) -> np.ndarray:
    """The volume in each group of faces, below 0 if it is inside out. From its middle, so that a hole does little."""
    corners, count = vertices[faces], np.maximum(np.bincount(group), 1)
    middle = np.column_stack([np.bincount(group, along) / count for along in corners.mean(axis=1).T])
    a, b, c = (corners - middle[group][:, None]).transpose(1, 0, 2)
    return np.bincount(group, np.einsum("ij,ij->i", a, np.cross(b, c)) / 6)
