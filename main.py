#!/usr/bin/env python3
"""
main.py
=======
Main entry point demonstrating all modules of the LEO-SFC system.

Usage
-----
# Quick demo (1 instance, 2 epochs):
  python main.py --mode demo

# Full experiment (50 users, 15 epochs):
  python main.py --mode experiment --config config/full_matlab.json

# Run unit tests:
  python main.py --mode test

# Reproduce paper figures from existing results:
  python main.py --mode figures --results data/paper50/full_matlab_results.json

  # Generate all figures from results:
python main.py --mode figures --results data/paper50/full_matlab_results.json
Assumptions
-----------
- PuLP is installed: pip install pulp
- matplotlib is installed: pip install matplotlib
- The system is run from the leo_sfc/ directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Ensure package is importable regardless of working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

#from src.instance_generator import InstanceGenerator, load_config, print_instance_info

# To use MATLAB
from src.instance_generator_matlab import InstanceGeneratorMatlab as InstanceGenerator, load_config
from src.instance_generator import print_instance_info   # keep for the pretty-printer
# To HERE

from src.preprocessing import run_preprocessing
from src.sa import run_sa
from src.milp import solve_epoch
from src.baselines import solve_b1, solve_b2, solve_b3
from src.metrics import (
    compute_risk_exact, compute_risk_bounds, compute_cap_use,
    compute_migrations, verify_risk_bounds, verify_migration_epigraph,
    check_capacity_constraints,
)
from src.experiment import run_experiment
from src.placement_logger import serialize_placement
from analysis.placement_report import print_placement_record


# ---------------------------------------------------------------------------
# Demo mode: single instance walkthrough with console output
# ---------------------------------------------------------------------------

def run_demo(config_path: str = "config/full_matlab.json") -> None:
    """Run the same validated experiment pipeline on two epochs."""
    from src.experiment import run_instance
    config=load_config(config_path)
    config.update(num_epochs=2,sa_iterations=1000,sa_time_limit_s=5,
                  time_limit_s=30,time_limit_exact_s=30)
    records=[]
    run_instance(config,0,records,config_path=config_path)
    for r in records:
        print(r["method"],r["epoch"],r["status"],"risk=",r["risk_ex"],
              "within_epoch_budget=",r["within_epoch_budget"])


def run_placements(config_path: str = "config/full_matlab.json",epochs: int = 3) -> None:
    """Run the same pipeline with pure-Python topology and display valid placements."""
    from src.experiment import run_instance
    config=load_config(config_path)
    config.update(num_epochs=epochs,topology_backend="python")
    records,placements=[],[]
    run_instance(config,0,records,config_path=config_path,placement_records=placements)
    for record in placements:
        print_placement_record(record)


def run_figures(
    results_path: str,
    output_dir: str = "data/reruns",
    methods: list = None,
) -> None:
    """
    Generate all evaluation figures from a saved results JSON file.

    Produces up to 10 PDF figures plus an extended statistics table on stdout.

    Usage:
      python main.py --mode figures --results data/paper50/full_matlab_results.json
      python main.py --mode figures --results data/paper50/full_matlab_results.json \\
          --methods B1 proposed_coarse proposed_exact
    """
    from analysis.figures import generate_all_figures
    generate_all_figures(results_path, output_dir=output_dir, verbose=True,
                         methods=methods or None)


# ---------------------------------------------------------------------------
# Test mode
# ---------------------------------------------------------------------------

def run_tests() -> None:
    """Run the full unit test suite."""
    import pytest
    result = pytest.main(["tests", "-v", "--tb=short"])
    sys.exit(result)


# ---------------------------------------------------------------------------
# Argument parsing and dispatch
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="LEO-SFC: Risk-Aware SFC Provisioning in LEO Networks"
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "experiment", "figures", "test", "placements"],
        default="demo",
        help="Execution mode (default: demo)",
    )
    parser.add_argument(
        "--config",
        default="config/full_matlab.json",
        help="Path to scenario configuration JSON",
    )
    parser.add_argument(
        "--results",
        default="data/paper50/full_matlab_results.json",
        help="Path to results JSON (for figures mode)",
    )
    parser.add_argument(
        "--output-dir",
        default="data/reruns",
        help="Directory for output files",
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Limit number of instances (for quick runs)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of epochs for placements mode (default: 3)",
    )
    parser.add_argument(
        "--placements-file",
        default=None,
        help="Load pre-saved *_placements.json instead of re-solving",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        metavar="METHOD",
        default=None,
        help="Subset of methods to include in figures "
             "(e.g. --methods B1 proposed_coarse proposed_exact). "
             "Default: all methods present in the results file.",
    )

    args = parser.parse_args()

    # Strip commas users may type as separators (e.g. --methods B1, B2, B3)
    if args.methods:
        args.methods = [m.strip(",") for m in args.methods if m.strip(",")]

    if args.mode == "demo":
        run_demo(args.config)
    elif args.mode == "experiment":
        run_experiment(
            args.config,
            output_dir=args.output_dir,
            verbose=True,
            max_instances=args.max_instances,
        )
    elif args.mode == "figures":
        run_figures(args.results, args.output_dir, methods=args.methods)
    elif args.mode == "test":
        run_tests()
    elif args.mode == "placements":
        if args.placements_file:
            from analysis.placement_report import display_placements
            display_placements(args.placements_file)
        else:
            run_placements(args.config, epochs=args.epochs)


if __name__ == "__main__":
    main()