"""The Modal image a training run's containers use, recorded so serving can match it.

A launcher calls ``remember_run_image`` when it builds its app. Once ``app.run``
has built the image, ``run_image_id`` returns its ID for ``TrainingRun.image_id``,
and ``SglangRecipe.from_training_run`` serves checkpoints on that same image.
"""

from __future__ import annotations

import weakref
from typing import Any

_IMAGES: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


def remember_run_image(app: Any, image: Any) -> None:
    _IMAGES[app] = image


def run_image_id(app: Any) -> str:
    """The built image's ID, or empty when none was remembered or it isn't built yet."""
    image = _IMAGES.get(app)
    return getattr(image, "object_id", None) or "" if image is not None else ""
