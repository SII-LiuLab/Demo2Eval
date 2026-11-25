"""RoboSnap Appendix A.1.1 diagnostics, independent of frozen DEMO2EVAL scoring.

Paper: https://arxiv.org/html/2607.06699v1#A1.SS1
Histogram support and Gabor parameters below are inferred, not authors-code exact.
No registration, masks, physics steps, remote calls, or implicit weight downloads.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

METRICS = ("psnr_db", "ssim", "lpips_alex", "sift_mr", "rgb_emd", "gabor_l1")
VERSION = "robosnap-a111-1"


@dataclass(frozen=True)
class InferredSettings:
    version: str = "hist-centres-gabor-energy-1"
    wavelengths: tuple[float, float, float] = (4.0, 8.0, 16.0)
    sigma: float = 4.0
    kernel: int = 31
    gamma: float = 0.5
    phase: float = 0.0
    epsilon: float = 1e-12
    # Uniform bins [0,256), centres 2,6,...254, distances in intensity units.
    histogram_support: str = "uniform64-centres-0-256"

    def __post_init__(self):
        if (
            self.version != "hist-centres-gabor-energy-1"
            or self.histogram_support != "uniform64-centres-0-256"
            or len(self.wavelengths) != 3
            or not all(
                np.isfinite(v) and v > 0
                for v in (*self.wavelengths, self.sigma, self.gamma, self.epsilon)
            )
            or not np.isfinite(self.phase)
            or not isinstance(self.kernel, int)
            or self.kernel < 3
            or self.kernel % 2 == 0
        ):
            raise ValueError("invalid versioned inferred metric settings")


def _rgb(image):
    image = np.asarray(image)
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 7
    ):
        raise ValueError("expected uint8 HWC RGB, at least 7 pixels per dimension")
    return image


def _resize(image, size):
    from PIL import Image

    return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BICUBIC))


def _gray(image, size):
    import cv2

    return cv2.cvtColor(_resize(image, size), cv2.COLOR_RGB2GRAY)


def sift_ratio(a, b):
    import cv2

    sift = cv2.SIFT_create(nfeatures=800)
    ka, da = sift.detectAndCompute(_gray(a, (640, 360)), None)
    kb, db = sift.detectAndCompute(_gray(b, (640, 360)), None)
    if da is None or db is None or min(len(ka), len(kb)) == 0:
        return 0.0  # Explicit no-descriptor convention, not an unavailable dependency.
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = sum(len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance for pair in matches)
    return good / min(len(ka), len(kb))


def rgb_emd(a, b):
    """W1 of normalized channel histograms on ordered intensity-bin centres."""
    distances = []
    for c in range(3):
        ha = np.histogram(a[..., c], bins=64, range=(0, 256))[0] / a[..., c].size
        hb = np.histogram(b[..., c], bins=64, range=(0, 256))[0] / b[..., c].size
        distances.append(np.abs(np.cumsum(ha - hb)[:-1]).sum() * 4.0)
    return float(np.mean(distances))


def gabor_descriptor(image, settings: InferredSettings | None = None):
    import cv2

    settings = settings or InferredSettings()
    gray = _gray(image, (256, 144)).astype(np.float64) / 255.0
    energies = []
    for orientation in range(8):
        for wavelength in settings.wavelengths:
            kernel = cv2.getGaborKernel(
                (settings.kernel, settings.kernel),
                settings.sigma,
                orientation * np.pi / 8,
                wavelength,
                settings.gamma,
                settings.phase,
                ktype=cv2.CV_64F,
            )
            response = cv2.filter2D(gray, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101)
            energies.append(np.mean(response**2))
    energy = np.asarray(energies)
    return energy / (np.linalg.norm(energy) + settings.epsilon)


def lpips_tensor(image):
    import torch

    return (
        torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0).float() / 127.5
        - 1.0
    )


class LocalLPIPS:
    """Official LPIPS 0.1 AlexNet; both checkpoints must be explicitly local.

    AlexNet path: torchvision full AlexNet state_dict. LPIPS path: official v0.1
    alex.pth linear weights. Random construction disables torchvision downloads;
    every feature and learned linear weight is then replaced and strictly checked.
    """

    def __init__(self, alexnet: Path, linear: Path, *, device: str = "cpu"):
        for path in (alexnet, linear):
            if not path.is_absolute() or not path.is_file():
                raise ValueError("LPIPS requires two existing absolute checkpoint paths")
        import lpips
        import torch
        from torchvision.models import alexnet as make_alexnet

        backbone = make_alexnet(weights=None)
        backbone.load_state_dict(
            torch.load(alexnet, map_location="cpu", weights_only=True), strict=True
        )
        model = lpips.LPIPS(
            net="alex", version="0.1", pretrained=False, pnet_rand=True, verbose=False
        )
        features = backbone.features.state_dict()
        model.net.load_state_dict(
            {k: features[k.split(".", 1)[1]] for k in model.net.state_dict()}, strict=True
        )
        heads = torch.load(linear, map_location="cpu", weights_only=True)
        expected = {f"lin{i}.{k}" for i in range(5) for k in getattr(model, f"lin{i}").state_dict()}
        if set(heads) != expected:
            raise ValueError("expected official LPIPS 0.1 AlexNet linear checkpoint")
        for i in range(5):
            prefix = f"lin{i}."
            getattr(model, f"lin{i}").load_state_dict(
                {k[len(prefix) :]: v for k, v in heads.items() if k.startswith(prefix)}, strict=True
            )
        self.model = model.eval().requires_grad_(False).to(device)
        self.device = device
        self.paths = {"alexnet": str(alexnet), "linear": str(linear)}

    def __call__(self, a, b):
        import torch

        with torch.inference_mode():
            return float(
                self.model(
                    lpips_tensor(a).to(self.device),
                    lpips_tensor(b).to(self.device),
                    normalize=False,
                ).item()
            )


class VisualAlignment:
    def __init__(self, settings: InferredSettings | None = None, lpips: Callable | None = None):
        self.settings, self.lpips = settings or InferredSettings(), lpips

    def metadata(self):
        dependencies = {}
        for name in (
            "numpy",
            "Pillow",
            "scikit-image",
            "opencv-python",
            "torch",
            "torchvision",
            "lpips",
        ):
            try:
                dependencies[name] = version(name)
            except PackageNotFoundError:
                dependencies[name] = None
        return {
            "version": VERSION,
            "paper": "https://arxiv.org/html/2607.06699v1",
            "inferred_settings": asdict(self.settings),
            "dependencies": dependencies,
            "lpips_weights": getattr(self.lpips, "paths", None),
            "lpips_device": getattr(self.lpips, "device", None),
            "unavailable": {"lpips_alex": "explicit local weights not supplied"}
            if self.lpips is None
            else {},
            "exact_psnr": "+inf (not capped)",
            "scope": "full RGB diagnostic; no physics/task acceptance; no authors-code exact claim",
        }

    def __call__(self, reference, rendered):
        from skimage.metrics import structural_similarity

        a, b = _rgb(reference), _rgb(rendered)
        if a.shape != b.shape:
            b = _resize(b, (a.shape[1], a.shape[0]))
        mse = float(np.mean((a.astype(np.float64) / 255 - b.astype(np.float64) / 255) ** 2))
        return {
            "psnr_db": float(-10 * np.log10(mse)) if mse else float("inf"),
            "ssim": float(
                structural_similarity(
                    a,
                    b,
                    channel_axis=-1,
                    data_range=255,
                    win_size=7,
                    gaussian_weights=False,
                    use_sample_covariance=True,
                )
            ),
            "lpips_alex": self.lpips(a, b) if self.lpips is not None else None,
            "sift_mr": sift_ratio(a, b),
            "rgb_emd": rgb_emd(a, b),
            "gabor_l1": float(
                np.mean(
                    np.abs(gabor_descriptor(a, self.settings) - gabor_descriptor(b, self.settings))
                )
            ),
        }


def compare_pairs(pairs: Iterable, metric=None):
    """Consume (actual camera ID, source index, source RGB, rendered RGB).

    Return separate frame-weighted and equal-view means. Unavailable values count
    explicitly and never turn into zeros; an incomplete metric has no total mean.
    """
    metric = metric if metric is not None else VisualAlignment()
    rows, seen = [], set()
    for camera, frame, reference, rendered in pairs:
        if (
            not isinstance(camera, str)
            or not camera
            or not isinstance(frame, (int, np.integer))
            or frame < 0
        ):
            raise ValueError(
                "pairs need explicit camera IDs and nonnegative integer source indices"
            )
        if (camera, int(frame)) in seen:
            raise ValueError("duplicate camera/source frame")
        seen.add((camera, int(frame)))
        values = metric(reference, rendered)
        if set(values) != set(METRICS):
            raise ValueError("metric must return the six named components")
        rows.append({"camera": camera, "frame": int(frame), **values})
    if not rows:
        raise ValueError("no image pairs")

    def summary(selected):
        out = {"frames": len(selected)}
        for name in METRICS:
            values = [r[name] for r in selected if r[name] is not None]
            if any(
                np.isnan(v) or np.isneginf(v) or (np.isposinf(v) and name != "psnr_db")
                for v in values
            ):
                raise ValueError("invalid metric value")
            out[name] = {
                "available": len(values),
                "unavailable": len(selected) - len(values),
                "mean": float(np.mean(values)) if len(values) == len(selected) else None,
            }
        return out

    views = {
        c: summary([r for r in rows if r["camera"] == c])
        for c in dict.fromkeys(r["camera"] for r in rows)
    }
    equal = {
        k: float(np.mean([v[k]["mean"] for v in views.values()]))
        if all(v[k]["mean"] is not None for v in views.values())
        else None
        for k in METRICS
    }
    return {
        "metadata": metric.metadata() if hasattr(metric, "metadata") else {"fixture": True},
        "views": views,
        "frame_weighted": summary(rows),
        "equal_view_mean": equal,
        "rows": rows,
    }


def rollout_pairs(bundle, rollout: Path, cameras: tuple[str, ...]):
    """Reuse DEMO2EVAL readers; all source indices per selected view, never video FPS.

    Accept standard complete rollout videos or frames.npz with explicit indices.
    Sparse packets deliberately fail: first-frame pairs use compare_pairs directly.
    Caller/host must authorize these resources and establish rollout provenance.
    """
    from demo2eval.adapters.datasets import frames
    from demo2eval.adapters.datasets.video import video_frames

    streams = {s.name: s for s in bundle.streams if s.kind == "rgb"}
    if not cameras or len(set(cameras)) != len(cameras) or not set(cameras) <= streams.keys():
        raise ValueError("select distinct actual source camera identities")
    from contextlib import ExitStack

    with ExitStack() as stack:
        packet = (
            stack.enter_context(np.load(rollout / "frames.npz", allow_pickle=False))
            if (rollout / "frames.npz").is_file()
            else None
        )
        for camera in cameras:
            count = streams[camera].samples
            with ExitStack() as view:
                real = view.enter_context(frames(bundle, camera))
                if packet is not None:
                    if not np.array_equal(packet[f"indices_{camera}"], np.arange(count)):
                        raise ValueError("complete source-frame indices required")
                    simulated = iter(packet[f"rgb_{camera}"])
                else:
                    simulated = view.enter_context(video_frames(rollout / f"{camera}.mp4"))
                actual = 0
                for index, (a, b) in enumerate(zip(real, simulated, strict=True)):
                    actual += 1
                    yield camera, index, a, b
                if actual != count:
                    raise ValueError("decoded frame count differs from source inventory")


def main(argv=None):
    """Optional isolated image-pair entry; no root CLI registration or jobs."""
    import argparse

    import yaml
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "rendered", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--alexnet", type=Path)
    parser.add_argument("--lpips-linear", type=Path)
    args = parser.parse_args(argv)
    if any(
        p is not None and not p.is_absolute()
        for p in (args.reference, args.rendered, args.output, args.alexnet, args.lpips_linear)
    ):
        parser.error("all paths must be absolute")
    if bool(args.alexnet) != bool(args.lpips_linear):
        parser.error("supply both local checkpoints or neither")
    perceptual = LocalLPIPS(args.alexnet, args.lpips_linear) if args.alexnet else None
    with Image.open(args.reference) as a, Image.open(args.rendered) as b:
        result = compare_pairs(
            [(args.camera, args.frame, np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB")))],
            VisualAlignment(lpips=perceptual),
        )
    args.output.write_text(yaml.safe_dump(result, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
