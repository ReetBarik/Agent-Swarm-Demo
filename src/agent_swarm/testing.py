"""Test doubles that let the Ensemble Launcher plumbing run without GPUs or a model."""

import time

from ensemble_launcher.ensemble.actor import PrivateActor, action


class EchoGenerator(PrivateActor):
    """Stands in for ``PrivateVLLMInference``: same ``generate`` action shape, no model.

    ``sampling_params={"delay": s}`` makes the call sleep ``s`` seconds, which lets a test
    control the order in which replies come back.
    """

    @action
    def generate(self, prompts, sampling_params=None):
        time.sleep((sampling_params or {}).get("delay", 0.0))
        return [f"echo:{p}" for p in prompts]
