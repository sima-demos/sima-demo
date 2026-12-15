"""Runs the SiMa demos on a DevKit: setup, up, down, status, logs."""

from importlib.metadata import version

from sima_demo.context import Context, Host
from sima_demo.demo import Demo
from sima_demo.settings import Setting
from sima_demo.steps import Problem, StatusPart, Step, StepFailed

__version__ = version("sima-demo")

__all__ = ["Context", "Demo", "Host", "Problem", "Setting", "StatusPart", "Step", "StepFailed"]
