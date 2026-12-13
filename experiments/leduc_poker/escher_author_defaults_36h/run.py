"""Experiment 52: Experiment 51's exact workflow with author-default networks/replay."""
from __future__ import annotations

from functools import partial

from experiments.leduc_poker.escher_chance_corrected_36h import run as protocol
from .config import build_config

run_training = partial(protocol.run_training, config_builder=build_config)
run_evaluation = partial(protocol.run_evaluation, config_builder=build_config)
aggregate = partial(protocol.aggregate, config_builder=build_config)


def main() -> None:
    protocol.main(config_builder=build_config, description=__doc__)


if __name__ == "__main__":
    main()
