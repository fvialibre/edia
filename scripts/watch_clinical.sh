#!/usr/bin/env bash
# Open the read-only live clinical workshop dashboard inside the running EDIA pod.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
KUBECONFIG_PATH="${KUBECONFIG:-${REPO_ROOT}/kubeconfig-edia.yaml}"
DEPLOY_NAME="${DEPLOY_NAME:-deploy/edia}"

exec kubectl --kubeconfig "${KUBECONFIG_PATH}" exec -it "${DEPLOY_NAME}" -- python workshop_dashboard.py -w "$@"
