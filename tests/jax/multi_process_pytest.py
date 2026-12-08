# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Pytest worker for multi_process_launch.sh. Initialize JAX before test collection."""

from pathlib import Path
import sys

import jax
import pytest


if __name__ == "__main__":
    coordinator, rank, size, *pytest_args = sys.argv[1:]
    jax.distributed.initialize(
        coordinator_address=coordinator,
        process_id=int(rank),
        num_processes=int(size),
        local_device_ids=[0],
    )
    try:
        assert jax.local_device_count() == 1 and jax.local_devices()[0].platform == "gpu"
        assert jax.device_count() == int(size)
        raise SystemExit(
            pytest.main(["-c", str(Path(__file__).with_name("pytest.ini")), *pytest_args])
        )
    finally:
        jax.distributed.shutdown()
