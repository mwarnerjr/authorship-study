"""GPU device selection.

Forces HSA_OVERRIDE_GFX_VERSION=10.3.0 -- a workaround for AMD GPUs (e.g.
the RX 6700 XT / gfx1031) whose architecture isn't in ROCm's
officially-compiled kernel list, but which run correctly against the
nearest supported architecture's (gfx1030) kernels. Verified: without the
override, a matmul on this hardware raises "HIP error: invalid device
function"; with it, GPU is ~15x faster than CPU for the same op.

This is a hard override, not a setdefault: this machine's ~/.bashrc
already exports HSA_OVERRIDE_GFX_VERSION=10.3.1, which looks plausible
(it's this GPU's own gfx1031, spelled as a version number) but does NOT
work -- it tells HIP the hardware already is what it is, so no fallback
kernels get loaded, and ops like a simple tensor comparison fail the same
"invalid device function" way. 10.3.0 is the value verified to work end
to end. A setdefault here would silently defer to the broken ambient
value and reintroduce this bug. Harmless on machines without an AMD GPU.
"""

from __future__ import annotations

import os

os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"

import torch  # noqa: E402  (must come after the env var override above)


def get_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
