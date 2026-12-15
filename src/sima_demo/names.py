"""The names a demo gives its settings, roles and parts."""

import re

# A setting's key or a role's name: lower case letters, digits and `_`, so that an environment
# variable made of it upper-cased (SIMA_DEMO_<KEY>) names exactly one.
NAME = re.compile(r"[a-z0-9_]+")
# A part's name: also `-`, as it names its container (`<demo>-<part>`) and its log file.
PART_NAME = re.compile(r"[a-z0-9_-]+")
