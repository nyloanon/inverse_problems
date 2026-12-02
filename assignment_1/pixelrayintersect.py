import numpy as np
import matplotlib.pyplot as plt


def pixel_intersection_length(x, y, receiverx, receivery, rayvectorx, rayvectory, debug=False):
    """
    Calculates the intersection lengths of a straight ray passing through a pixel grid.

    The ray ends at the receiver and comes in from the direction (rayvectorx, rayvectory).
    y is positive downwards, so a receiver at the surface has receivery = 0, and a ray coming
    up from below has rayvectory > 0.

    Parameters
    ----------
    x : np.ndarray
        1D array of x pixel centres, evenly spaced and increasing.
    y : np.ndarray
        1D array of y pixel centres, evenly spaced and increasing (positive downwards).
    receiverx : float
        The x position of the receiver.
    receivery : float
        The y position of the receiver. It may lie outside the grid, e.g. at the surface above it.
    rayvectorx : float
        x component of a vector pointing in the direction the ray is coming from.
    rayvectory : float
        y component of a vector pointing in the direction the ray is coming from.
    debug : bool, optional
        If True, generates a debug plot. Default is False.

    Returns
    -------
    r : np.ndarray of int
        Row index of each pixel the ray crosses, i.e. the index into y.
    c : np.ndarray of int
        Column index of each pixel the ray crosses, i.e. the index into x.
    L : np.ndarray of float
        Length of the ray inside each of those pixels, in the same units as x and y.

    The three arrays have the same length, so the lengths can be placed in an image of the grid with
        Z = np.zeros((len(y), len(x)))
        Z[r, c] = L
    If the ray misses the grid, all three arrays are empty.

    (C) Aslak Grinsted, Niels Bohr Institute 2025
    """

    no_hit = (np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float))

    dx = x[1] - x[0]
    dy = y[1] - y[0]

    # work in pixel units: pixel (r, c) covers [c - 0.5, c + 0.5] x [r - 0.5, r + 0.5]
    curx = (receiverx - x[0]) / dx
    cury = (receivery - y[0]) / dy

    ux = rayvectorx / dx
    uy = rayvectory / dy

    dlr = np.sign(ux)
    dud = np.sign(uy)
    # FIRST: move to the first point where the ray enters the grid
    if curx > len(x) - 0.5:
        if dlr >= 0:
            return no_hit
        dt = (len(x) - 0.5 - curx) / ux
        curx = len(x) - 0.5
        cury += uy * dt
    if curx < -0.5:
        if dlr <= 0:
            return no_hit
        dt = (-0.5 - curx) / ux
        curx = -0.5
        cury += uy * dt
    if cury > len(y) - 0.5:
        if dud >= 0:
            return no_hit
        dt = (len(y) - 0.5 - cury) / uy
        curx += ux * dt
        cury = len(y) - 0.5
    if cury < -0.5:
        if dud <= 0:
            return no_hit
        dt = (-0.5 - cury) / uy
        curx += ux * dt
        cury = -0.5

    hitlist = []

    tol = max(len(x), len(y)) * np.finfo(float).eps
    max_steps = 2 * (len(x) + len(y)) + 10  # a straight ray cannot cross more pixels than this
    while (
        (curx + dlr * tol >= -0.5)
        & (curx + dlr * tol <= len(x) - 0.5)
        & (cury + dud * tol >= -0.5)
        & (cury + dud * tol <= len(y) - 0.5)
        & (len(hitlist) < max_steps)
    ):
        bottomy = dud * (np.floor(dud * cury + 0.5) + 0.5)  # next pixel edge in y
        if ux != 0:
            sidex = dlr * (np.floor(dlr * curx + 0.5) + 0.5)  # next pixel edge in x
            Dx = sidex - curx
            dt = Dx / ux
            Dy = uy * dt
            if np.abs(Dy) < np.abs(bottomy - cury):
                hitlist.append([curx + Dx / 2, cury + Dy / 2, Dx, Dy])
                cury += Dy
                curx = sidex
                continue
        # the ray reaches the y edge first
        Dy = bottomy - cury
        dt = Dy / uy
        Dx = ux * dt
        hitlist.append([curx + Dx / 2, cury + Dy / 2, Dx, Dy])
        cury = bottomy
        curx += Dx
    hitlist = np.array(hitlist)

    if len(hitlist) == 0:
        return no_hit

    c = (hitlist[:, 0] + 0.5).astype(int)
    r = (hitlist[:, 1] + 0.5).astype(int)

    # convert back to real units
    hitlist = hitlist * np.array([dx, dy, dx, dy]) + np.array([x[0], y[0], 0, 0])

    L = np.sqrt(hitlist[:, 2] ** 2 + hitlist[:, 3] ** 2)

    if debug:
        Z = np.zeros((len(y), len(x)))
        Z[r, c] = L
        X, Y = np.meshgrid(x, y)
        plt.pcolormesh(X, Y, Z, edgecolor="k", lw=0.2, cmap="Reds")
        plt.plot(hitlist[:, 0], hitlist[:, 1], "rx")
        plt.gca().invert_yaxis()
        plt.plot(receiverx, receivery, "r*", markersize=10)
        plt.axis("equal")
        plt.colorbar(label="Intersection length")
        plt.title("Ray Pixel Intersection debug plot")

    return r, c, L
