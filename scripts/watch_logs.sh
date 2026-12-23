#!/usr/bin/env bash
# Poll recent EDIA pod logs every 2s (avoids CCAD kubelet fsnotify watcher limit on `logs -f`).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
KUBECONFIG_PATH="${KUBECONFIG:-${REPO_ROOT}/kubeconfig-edia.yaml}"
DEPLOY_NAME="${DEPLOY_NAME:-deploy/edia}"
LINES="${LINES:-40}"

while true; do
  clear
  echo "=== ${DEPLOY_NAME} logs (last ${LINES} lines) — $(date '+%Y-%m-%d %H:%M:%S') ==="
  kubectl --kubeconfig "${KUBECONFIG_PATH}" logs "${DEPLOY_NAME}" --tail="${LINES}" || true
  sleep 2
done
