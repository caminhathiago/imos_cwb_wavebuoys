"""wavebuoy_nrt -- importing the package loads the environment (.env + .env.<AUSWAVES_ENV>),
see wavebuoy_nrt/core/env.py."""

from wavebuoy_nrt.core.env import load_environment

load_environment()
