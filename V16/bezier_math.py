# bezier_math.py
# Pure Bezier math utilities (no UI)

import numpy as np

def bezier_cubic(u, p0, p1, p2, p3):
    """Evaluate a cubic Bezier at u in [0,1]."""
    return ((1 - u) ** 3) * p0 + 3 * ((1 - u) ** 2) * u * p1 + 3 * (1 - u) * (u ** 2) * p2 + (u ** 3) * p3

def bezier_cubic_derivative(u, p0, p1, p2, p3):
    """First derivative d/du of a cubic Bezier."""
    return 3 * ((1 - u) ** 2) * (p1 - p0) + 6 * (1 - u) * u * (p2 - p1) + 3 * (u ** 2) * (p3 - p2)

def bezier_cubic_second_derivative(u, p0, p1, p2, p3):
    """Second derivative d2/du2 of a cubic Bezier."""
    term1 = (1.0 - u) * (p2 - 2 * p1 + p0)
    term2 = u * (p3 - 2 * p2 + p1)
    return 6.0 * (term1 + term2)

def derivative_coeffs(u):
    """Coefficients such that dy/du = sum_i c_i * p_i."""
    c0 = -3 * (1 - u) ** 2
    c1 = 3 * (1 - u) ** 2 - 6 * (1 - u) * u
    c2 = 6 * (1 - u) * u - 3 * u ** 2
    c3 = 3 * u ** 2
    return np.array([c0, c1, c2, c3])

def curvature_at_u(u, x_ctrl, y_ctrl):
    """
    Curvature kappa(u) for a parametric cubic curve x(u), y(u).
    x_ctrl, y_ctrl are arrays/lists of 4 values (control points for x and y).
    """
    dx_du = bezier_cubic_derivative(u, *x_ctrl)
    dy_du = bezier_cubic_derivative(u, *y_ctrl)
    d2x = bezier_cubic_second_derivative(u, *x_ctrl)
    d2y = bezier_cubic_second_derivative(u, *y_ctrl)
    denom = (dx_du * dx_du + dy_du * dy_du) ** 1.5
    if denom == 0:
        return float('nan')
    return (dx_du * d2y - dy_du * d2x) / denom

def find_u_for_t_local(seg_x_ctrl_seconds, t_local, max_iter=80, tol_rel=1e-9):
    """
    Solve B_x(u) = t_local for u using bisection. seg_x_ctrl_seconds are 4 control X values in seconds.
    Returns u in [0,1].
    """
    x0, x1, x2, x3 = seg_x_ctrl_seconds
    xmin = min(x0, x3); xmax = max(x0, x3)
    if t_local <= xmin:
        return 0.0
    if t_local >= xmax:
        return 1.0
    u_low, u_high = 0.0, 1.0
    u = 0.5
    tol = tol_rel * abs(x3 - x0)
    for _ in range(max_iter):
        u = 0.5 * (u_low + u_high)
        x_val = bezier_cubic(u, x0, x1, x2, x3)
        err = x_val - t_local
        if abs(err) <= tol:
            break
        if err < 0:
            u_low = u
        else:
            u_high = u
    return float(u)