#!/usr/bin/env bash
# Starts a daemon for one episode in the background: start.sh TASK SPLIT TASK_SET SEED NAME
cd "$(dirname "$0")/../.."
out=prototype/robocasa_agent/runs/$5
mkdir -p "$out"
nohup uv run python prototype/robocasa_agent/daemon.py --task "$1" --split "$2" --task-set "$3" --seed "$4" --out "$out" > "$out/daemon.log" 2>&1 &
