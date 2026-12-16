from pathlib import Path

import numpy as np


def lpips_tensor(image):
    import torch

    return (
        torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0).float() / 127.5
        - 1.0
    )


class LocalLPIPS:
    """Official LPIPS 0.1 AlexNet; both checkpoints must be explicitly local."""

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
