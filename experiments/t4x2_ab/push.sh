#!/usr/bin/env bash
# Push run.py to Kaggle as a PRIVATE 2x T4 script notebook. push and status and fetch need
# KAGGLE_USERNAME and a Kaggle key or token in the environment; build needs neither.
#   push.sh A|B|C|D|pilot|link build|push|status
#   push.sh A|B|C|D|pilot|link fetch N      # a new directory per session, never overwritten
set -euo pipefail
cd "$(dirname "$0")"
usage() { sed -n '2,5p' push.sh; exit 1; }
[ $# -ge 2 ] || usage
MODE="$1"
case "$MODE" in
  A|B|C) T=39600 ;;  # 11 h
  D) T=32400 ;;      # 9 h
  pilot) T=5400 ;;   # 1.5 h
  link) T=1800 ;;
  *) usage ;;
esac
T="${TIMEOUT:-$T}"
NAME="lamport-t4x2-$(echo "$MODE" | tr '[:upper:]' '[:lower:]')"
D="${BUILD_DIR:-/tmp/$NAME}"; mkdir -p "$D"
K="uvx -q --with six kaggle"
kernel_id() {
  : "${KAGGLE_USERNAME:?set KAGGLE_USERNAME}"
  echo "$(echo "$KAGGLE_USERNAME" | tr '[:upper:]' '[:lower:]')/$NAME"
}
build() {
  python3 - "$MODE" "$T" > "$D/kernel.py" <<'PY'
import glob, json, sys
names = ["linkprobe.py", "publish.py", *sorted(glob.glob("*.vllm.json")), "config.json",
         "config.pilot.json"]
files = {n: open(n).read() for n in names}
print(f"MODE = {sys.argv[1]!r}\nTIMEOUT = {int(sys.argv[2])}\nFILES = {files!r}\n")
print(open("run.py").read())
PY
}
case "$2" in
  build) build; echo "built $D/kernel.py" ;;
  push)
    ID="$(kernel_id)"
    build
    cat > "$D/kernel-metadata.json" <<JSON
{"id": "$ID", "title": "$NAME", "code_file": "kernel.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
 "kernel_sources": [], "model_sources": []}
JSON
    $K kernels push -p "$D" -t "$T" --accelerator NvidiaTeslaT4 ;;
  status) ID="$(kernel_id)"; $K kernels status "$ID" ;;
  fetch)
    ID="$(kernel_id)"
    S="$D/session-${3:?name the session, e.g. fetch 1}"
    mkdir "$S" || { echo "not overwriting $S" >&2; exit 1; }
    $K kernels output "$ID" -p "$S" || { rmdir "$S" 2>/dev/null; exit 1; }
    echo "fetched into $S" ;;
  *) usage ;;
esac
