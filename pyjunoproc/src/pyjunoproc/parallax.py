"""Parallax of a fisheye view. The spacecraft moves while an image is taken, so every strip sees the body from another place; rotating the
rays of all strips into one view is then not enough (in a close pass the colour channels end up several pixels apart, and by different
amounts across the disc). Here each ray is followed to the ellipsoid from the place where its strip was taken, and the point found there is
viewed again from one common place (the middle of the image)."""
import numpy as np

from .geometry import SWAP_YZ

NEAR, FAR = 1.05, 1.15      # rays passing the body: full correction up to NEAR body radii from its centre, none beyond FAR (other bodies, sky)


class Parallax:
    """Wraps a pointing (which must have `geometry`): calling it still gives the camera rotation, `reproject` moves rays between places."""

    def __init__(self, pointing, target, et_ref):
        self._pointing, self._target = pointing, target
        self._states = {}
        self._ref = self.state(et_ref)

    def __call__(self, et):
        return self._pointing(et)

    def __getattr__(self, name):
        return getattr(self._pointing, name)

    def state(self, et):
        """Spacecraft position (body-fixed, km), body-fixed -> J2000 rotation and radii at time et. Call from one thread (SPICE)."""
        if et not in self._states:
            vc, rbf, radii = self._pointing.geometry([et], self._target)
            vc, rbf = np.asarray(vc[0], float), np.asarray(rbf[0], float)
            self._states[et] = (rbf.T @ (-vc), rbf, np.asarray(radii, float))
        return self._states[et]

    def reproject(self, d, src, dst=None):
        """Directions d (N,3, J2000) seen from the state `src` as seen from the state `dst` (default: the reference)."""
        o, rbf, radii = src
        o_to, rbf_to, _ = self._ref if dst is None else dst
        d_bf = d @ rbf
        op, dp = o / radii, d_bf / radii
        a = np.einsum("ij,ij->i", dp, dp)
        b = dp @ op
        disc = b * b - a * (op @ op - 1.0)
        t = (-b - np.sqrt(np.maximum(disc, 0.0))) / a                       # first hit, or the closest approach of a ray that misses
        miss = np.sqrt(np.maximum(op @ op - b * b / a, 0.0))                # closest distance to the centre in body radii
        amount = np.where(t > 0, np.clip((FAR - miss) / (FAR - NEAR), 0.0, 1.0), 0.0)
        seen = o + np.maximum(t, 0.0)[:, None] * d_bf - o_to
        seen /= np.maximum(np.linalg.norm(seen, axis=1, keepdims=True), 1e-12)
        out = d + amount[:, None] * (seen @ rbf_to.T - d)
        return out / np.linalg.norm(out, axis=1, keepdims=True)



def rays(pointing, r_out, d_out, src, to_frame=False):
    """Parallax for directions in output coordinates: from a strip's place (`src`) to the reference, or back when to_frame is True."""
    q = SWAP_YZ @ np.asarray(r_out)
    d = d_out @ q
    d = pointing.reproject(d, pointing._ref, src) if to_frame else pointing.reproject(d, src)
    return d @ q.T
