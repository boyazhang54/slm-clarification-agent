#!/usr/bin/env bash
# Source this in the Rivermind cloud instance.
export RIVERMIND_DATA=/root/rivermind-data
export PATH="$RIVERMIND_DATA/venvs/nlp-clarification/bin:$PATH"
export XDG_CACHE_HOME="$RIVERMIND_DATA/cache"
export HF_HOME="$RIVERMIND_DATA/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$RIVERMIND_DATA/cache/torch"
export PIP_CACHE_DIR="$RIVERMIND_DATA/cache/pip"
export TMPDIR="$RIVERMIND_DATA/tmp"
