from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import keras


_SUPPORTED_BACKENDS = ("torch", "jax", "tensorflow")


def configure_keras_backend() -> str | None:
    """Ensure KERAS_BACKEND points to an installed backend before importing keras.

    Respects an explicit KERAS_BACKEND environment variable or an installed
    backend configured in ~/.keras/keras.json. If the configured/default backend
    (Keras defaults to 'tensorflow') is not installed, automatically selects the
    first available backend among ('torch', 'jax', 'tensorflow').

    Returns:
        The active backend name if available, otherwise None.
    """
    if "keras" in sys.modules:
        return sys.modules["keras"].backend.backend()

    env_backend = os.environ.get("KERAS_BACKEND")
    if env_backend:
        if importlib.util.find_spec(env_backend) is not None:
            return env_backend
        return None

    configured = "tensorflow"
    config_path = Path.home() / ".keras" / "keras.json"
    if config_path.is_file():
        try:
            configured = json.loads(config_path.read_text()).get("backend", "tensorflow")
        except Exception:
            configured = "tensorflow"

    if importlib.util.find_spec(configured) is not None:
        return configured

    for candidate in _SUPPORTED_BACKENDS:
        if importlib.util.find_spec(candidate) is not None:
            os.environ["KERAS_BACKEND"] = candidate
            return candidate

    return None


def require_keras():
    """Configure an available Keras backend and return the imported keras module."""
    if "keras" in sys.modules:
        return sys.modules["keras"]
    backend_name = configure_keras_backend()
    if backend_name is None:
        raise ImportError(
            "No Keras backend found. Install one of 'torch', 'jax', or 'tensorflow' "
            "and optionally set the KERAS_BACKEND environment variable."
        )
    import keras
    return keras


def save_model(nameprefix: str, model: keras.models.Model) -> None:
    """Save a Keras model to files.

    Args:
        nameprefix: Prefix for output files.
        model: Keras model to save.
    """
    model_json = model.to_json()
    open(nameprefix+'.json', 'w').write(model_json)
    model.save_weights(nameprefix+'.weights.h5')


def load_model(nameprefix: str) -> keras.models.Model:
    """Load a Keras model from files.

    Args:
        nameprefix: Prefix for input files.

    Returns:
        Loaded Keras model.
    """
    keras = require_keras()
    model = keras.models.model_from_json(open(nameprefix+'.json', 'r').read())
    model.load_weights(nameprefix+'.weights.h5')
    return model
