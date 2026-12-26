"""Pytest configuration isolating test runs from any developer-local .env file."""

from __future__ import annotations

import os

os.environ.setdefault("DOC_INTEL_DISABLE_DOTENV", "1")
