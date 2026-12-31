# Public import notes

This repository is a public research copy of KSNK_VST. The original Google Drive files are not modified.

Five source/configuration files in the public copy contain redacted deployment credentials or internal network addresses: `app_run.py`, `app_run-10-10-2026.py`, `excuted.py`, `find_camera.py`, and `openapi_auto.yaml`. Replace `__CONFIGURE_SECRET__`, `CONFIGURE_USERNAME`, `CONFIGURE_PASSWORD` and documentation-range addresses (192.0.2.0/24) with your own configuration before running. Never use the placeholders as actual credentials.

The initial review uses pattern-based checks; it is not a guarantee that the complete project is free of sensitive data. Source imports are not runtime-tested. Operational databases, secret stores, and unreviewed data must not be added to this public repository without review.
