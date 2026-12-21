"""Runs the SiMa demos on a DevKit: setup, up, down, status, logs, selftest."""

from importlib.metadata import version

from sima_demo.context import Context, Host
from sima_demo.demo import Demo
from sima_demo.host_parts import container_name
from sima_demo.parts import (
    HOST,
    Command,
    Container,
    Http,
    LogLines,
    Node,
    Page,
    PageHealth,
    Part,
    PythonApp,
    ReadyCheck,
    Stop,
)
from sima_demo.selftest import Result, Window, selftest_check
from sima_demo.settings import Setting
from sima_demo.steps import Problem, StatusPart, Step, StepFailed
from sima_demo.tools import Tool, ToolContext

__version__ = version("sima-demo")

__all__ = [
    "HOST",
    "Command",
    "Container",
    "Context",
    "Demo",
    "Host",
    "Http",
    "LogLines",
    "Node",
    "Page",
    "PageHealth",
    "Part",
    "Problem",
    "PythonApp",
    "ReadyCheck",
    "Result",
    "Setting",
    "StatusPart",
    "Step",
    "StepFailed",
    "Stop",
    "Tool",
    "ToolContext",
    "Window",
    "container_name",
    "selftest_check",
]
