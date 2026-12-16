#!/usr/bin/env bash
# Serve a local Bento through the OpenLLM 0.6.30 catalog interface.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/nano-bento.XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT

# Keep the user's configured repositories, Git configuration and Bento store intact.
unset OPENLLM_TEST_REPO
export OPENLLM_HOME="$work/openllm" BENTOML_HOME="$work/builder"
export BENTOML_HOST=127.0.0.1 CUDA_VISIBLE_DEVICES=""
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_ALLOW_PROTOCOL=file
export UV_CONSTRAINT="$work/constraints.txt"
printf '%s\n' bentoml==1.4.8 typer==0.20.0 setuptools==80.9.0 > "$UV_CONSTRAINT"

catalog="$work/catalog"
mkdir "$catalog"
BENTOML_HOME="$catalog/bentoml" bentoml build "$here" --version cpu
git init -q --initial-branch=main "$catalog"
git -C "$catalog" add -f bentoml/bentos
git -C "$catalog" -c user.name='Local build' -c user.email=local@example.invalid \
    commit -qm 'Package the local Fun-ASR-Nano service'

# OpenLLM requires a Git URL. Resolve only this placeholder to the local catalog.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.file://$catalog.insteadOf"
export GIT_CONFIG_VALUE_0=https://local.invalid/example/nano
openllm repo remove default
openllm repo remove nightly
openllm repo add nano "$GIT_CONFIG_VALUE_0"
openllm serve fun-asr-nano:cpu --repo nano --port "${PORT:-18417}"
