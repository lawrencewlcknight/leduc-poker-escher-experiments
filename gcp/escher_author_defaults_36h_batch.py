#!/usr/bin/env python3
"""Prepare Experiment 52: author-default networks/replay on five n2-standard-4 VMs."""
from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gcp import escher_chance_corrected_36h_batch as protocol
from experiments.leduc_poker.escher_author_defaults_36h.config import EXPERIMENT_ID

MODULE = "experiments.leduc_poker.escher_author_defaults_36h.run"
EXPERIMENT_LABEL = "escher-author-defaults-36h"
PROJECT_ID = protocol.PROJECT_ID
REGION = protocol.REGION
BUCKET_ROOT = protocol.BUCKET_ROOT
SERVICE_ACCOUNT = protocol.SERVICE_ACCOUNT
MAX_RUN_SECONDS = protocol.MAX_RUN_SECONDS

validate_cloud_target = partial(protocol.validate_cloud_target, experiment_id=EXPERIMENT_ID)
prepare = partial(protocol.prepare, experiment_id=EXPERIMENT_ID, module=MODULE,
                  experiment_label=EXPERIMENT_LABEL)


def main() -> None:
    protocol.main(experiment_id=EXPERIMENT_ID, module=MODULE,
                  experiment_label=EXPERIMENT_LABEL, description=__doc__)


if __name__ == "__main__":
    main()
