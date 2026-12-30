#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SCRIPT="$ROOT/download-funasr-model.sh"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/bin"
cat >"$TMP/bin/hf" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

printf '%s\n' "$*" >>"$HF_LOG"

if [[ "${HF_SKIP_CREATE:-0}" == 1 ]]; then
  exit 0
fi

out=
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [[ "${args[$i]}" == "--local-dir" ]]; then
    out="${args[$((i + 1))]}"
    break
  fi
done

[[ -n "$out" ]]
mkdir -p "$out"
for arg in "${args[@]}"; do
  case "$arg" in
    '*.gguf') : >"$out/all.gguf" ;;
    *.gguf) : >"$out/$arg" ;;
  esac
done
EOF
chmod +x "$TMP/bin/hf"

export PATH="$TMP/bin:$PATH"
export HF_LOG="$TMP/hf.log"

reset_case() {
  : >"$HF_LOG"
  rm -rf "$TMP/out"
}

assert_log() {
  grep -F -- "$1" "$HF_LOG" >/dev/null
}

assert_no_log() {
  if grep -F -- "$1" "$HF_LOG" >/dev/null; then
    printf 'unexpected log entry: %s\n' "$1" >&2
    cat "$HF_LOG" >&2
    exit 1
  fi
}

# One or two arguments historically fetched every precision, including the
# F16 file used by tests/run_regression.sh.
reset_case
(cd "$TMP" && bash "$SCRIPT" sensevoice >/dev/null)
assert_log "download FunAudioLLM/SenseVoiceSmall-GGUF --include *.gguf --local-dir funasr-gguf"

reset_case
bash "$SCRIPT" sensevoice "$TMP/out" f16 >/dev/null
assert_log "download FunAudioLLM/SenseVoiceSmall-GGUF sensevoice-small-f16.gguf --local-dir $TMP/out"
assert_log "download FunAudioLLM/fsmn-vad-GGUF fsmn-vad.gguf --local-dir $TMP/out"
assert_no_log "--include *.gguf"

reset_case
bash "$SCRIPT" sensevoice "$TMP/out" q8 >/dev/null
assert_log "download FunAudioLLM/SenseVoiceSmall-GGUF sensevoice-small-q8.gguf --local-dir $TMP/out"

reset_case
bash "$SCRIPT" paraformer "$TMP/out" f16 >/dev/null
assert_log "download FunAudioLLM/Paraformer-GGUF paraformer-f16.gguf --local-dir $TMP/out"

reset_case
bash "$SCRIPT" nano "$TMP/out" >/dev/null
assert_log "download FunAudioLLM/Fun-ASR-Nano-GGUF --include *.gguf --local-dir $TMP/out"

reset_case
bash "$SCRIPT" nano "$TMP/out" q8_0 >/dev/null
assert_log "download FunAudioLLM/Fun-ASR-Nano-GGUF funasr-encoder-f16.gguf qwen3-0.6b-q8_0.gguf --local-dir $TMP/out"

reset_case
bash "$SCRIPT" nano "$TMP/out" q4km >/dev/null
assert_log "download FunAudioLLM/Fun-ASR-Nano-GGUF funasr-encoder-f16.gguf qwen3-0.6b-q4km.gguf --local-dir $TMP/out"

reset_case
bash "$SCRIPT" sensevoice "$TMP/out" all >/dev/null
assert_log "download FunAudioLLM/SenseVoiceSmall-GGUF --include *.gguf --local-dir $TMP/out"

reset_case
bash "$SCRIPT" fsmn-vad "$TMP/out" >/dev/null
assert_log "download FunAudioLLM/fsmn-vad-GGUF fsmn-vad.gguf --local-dir $TMP/out"
[[ $(wc -l <"$HF_LOG") -eq 1 ]]

reset_case
if bash "$SCRIPT" sensevoice "$TMP/out" q4km >/dev/null 2>&1; then
  echo "sensevoice accepted an unsupported q4km variant" >&2
  exit 1
fi
[[ ! -s "$HF_LOG" ]]

mkdir -p "$TMP/empty-bin"
if PATH="$TMP/empty-bin" /bin/bash "$SCRIPT" sensevoice "$TMP/out" >"$TMP/stdout" 2>"$TMP/stderr"; then
  echo "download succeeded without a Hugging Face CLI" >&2
  exit 1
fi
[[ ! -s "$TMP/stdout" ]]
grep -F "need the Hugging Face CLI" "$TMP/stderr" >/dev/null

reset_case
if HF_SKIP_CREATE=1 bash "$SCRIPT" sensevoice "$TMP/out" >"$TMP/stdout" 2>"$TMP/stderr"; then
  echo "download succeeded without producing a GGUF file" >&2
  exit 1
fi
grep -F "no GGUF files found in $TMP/out" "$TMP/stderr" >/dev/null

# A mirror must be explicit, even when both CLIs are installed.
cp "$TMP/bin/hf" "$TMP/bin/modelscope"
# Keep the default client on PATH and record which executable is called.
echo 'echo called >>"$MS_CALLS"' >>"$TMP/bin/modelscope"
export MS_CALLS="$TMP/ms.calls"
reset_case
mkdir -p "$TMP/ms output"
MS_LOG="$TMP/ms.log"
HF_LOG="$MS_LOG" bash "$SCRIPT" --hub modelscope nano "$TMP/ms output" q8_0 >/dev/null
grep -Fx "download FunAudioLLM/Fun-ASR-Nano-GGUF funasr-encoder-f16.gguf qwen3-0.6b-q8_0.gguf --local-dir $TMP/ms output" "$MS_LOG" >/dev/null
grep -Fx "download FunAudioLLM/fsmn-vad-GGUF fsmn-vad.gguf --local-dir $TMP/ms output" "$MS_LOG" >/dev/null
[[ $(wc -l <"$MS_LOG") -eq 2 && $(wc -l <"$MS_CALLS") -eq 2 ]]

reset_case
bash "$SCRIPT" --hub modelscope paraformer "$TMP/out" all >/dev/null
assert_log "download FunAudioLLM/Paraformer-GGUF --include *.gguf --local-dir $TMP/out"

reset_case
bash "$SCRIPT" --hub modelscope vad "$TMP/out" >/dev/null
[[ $(wc -l <"$HF_LOG") -eq 1 ]]
assert_log "download FunAudioLLM/fsmn-vad-GGUF fsmn-vad.gguf --local-dir $TMP/out"

reset_case
if bash "$SCRIPT" --hub other nano "$TMP/out" >/dev/null 2>&1; then
  echo "unknown hub accepted" >&2
  exit 1
fi
[[ ! -s "$HF_LOG" ]]

reset_case
mkdir -p "$TMP/out"
: >"$TMP/out/fsmn-vad.gguf"
if HF_SKIP_CREATE=1 bash "$SCRIPT" --hub modelscope nano "$TMP/out" q8_0 >"$TMP/stdout" 2>"$TMP/stderr"; then
  echo "a cached VAD hid a missing Nano model" >&2
  exit 1
fi
grep -F 'funasr-encoder-f16.gguf' "$TMP/stderr" >/dev/null

reset_case
rm "$TMP/bin/modelscope"
if PATH="$TMP/bin" /bin/bash "$SCRIPT" --hub modelscope sensevoice "$TMP/out" >"$TMP/stdout" 2>"$TMP/stderr"; then
  echo "missing ModelScope CLI silently fell back to Hugging Face" >&2
  exit 1
fi
[[ ! -s "$HF_LOG" ]]
grep -F 'ModelScope CLI' "$TMP/stderr" >/dev/null

# Older environments only ship huggingface-cli.
reset_case
mv "$TMP/bin/hf" "$TMP/bin/huggingface-cli"
ln -s "$(command -v bash)" "$TMP/bin/bash"
ln -s "$(command -v mkdir)" "$TMP/bin/mkdir"
PATH="$TMP/bin" bash "$SCRIPT" sensevoice "$TMP/out" f32 >/dev/null
assert_log "download FunAudioLLM/SenseVoiceSmall-GGUF sensevoice-small.gguf --local-dir $TMP/out"

echo "download-funasr-model contract tests passed"
