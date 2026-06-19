#!/bin/bash -eu

pyrefly check mos.py

ruff format *.py
ruff check --select I --fix *.py
ruff check --fix *.py
