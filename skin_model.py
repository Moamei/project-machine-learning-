from __future__ import annotations


CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def build_skin_model(num_classes: int = len(CLASS_NAMES), pretrained: bool = False):
    import torch

    try:
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError as exc:
        raise RuntimeError(
            "Installez les dépendances d’image avec `python -m pip install -r requirements-vision.txt`."
        ) from exc

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model
