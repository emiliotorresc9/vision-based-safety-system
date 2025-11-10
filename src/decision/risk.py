# src/decision/risk.py
import math
from collections import deque

class DistanceEstimator:
    """
    Distancia monocular aproximada: z ≈ k / h
    - h: altura del bounding box (pixeles)
    - k: constante a calibrar (pixels·metros). Empieza con 6000 para 480p–720p.
    Se aplica un pequeño suavizado por mediana.
    """
    def __init__(self, k_ped: float = 6000.0, smooth: int = 3):
        self.k = float(k_ped)
        self.hist = {}  # track_id -> deque
        self.smooth = int(smooth)

    def estimate(self, key: str, bbox_h: int):
        if bbox_h <= 0:
            return None
        z = self.k / float(bbox_h)
        dq = self.hist.setdefault(key, deque(maxlen=self.smooth))
        dq.append(z)
        zs = sorted(dq)
        return zs[len(zs)//2]  # mediana

def ttc(z_now, z_prev, dt, eps=0.2):
    """
    TTC = z_now / v_rel, con v_rel ≈ (z_prev - z_now)/dt
    Si v_rel ≤ eps -> TTC = inf (no hay acercamiento claro).
    """
    if z_now is None or z_prev is None or dt <= 0:
        return math.inf
    v_rel = (z_prev - z_now) / dt
    if v_rel <= eps:
        return math.inf
    return z_now / v_rel
