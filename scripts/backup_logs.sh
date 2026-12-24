#!/usr/bin/env bash
# Pull and verify a timestamped backup of /app/logs from CCAD Kubernetes,
# and optionally push it over SSH to a remote backup server (e.g. jupiterace).
#
# Option A — Run nightly on jupiterace.famaf.unc.edu.ar via cron:
#   0 3 * * * KUBECONFIG=~/kubeconfig-edia.yaml BACKUP_DIR=~/edia_backups ~/backup_logs.sh
#
# Option B — Run from your laptop and push to jupiterace via SSH:
#   REMOTE_DEST="givetta@jupiterace.famaf.unc.edu.ar:~/edia_backups/" ./scripts/backup_logs.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
KUBECONFIG_PATH="${KUBECONFIG:-${REPO_ROOT}/kubeconfig-edia.yaml}"
BACKUP_DIR="${BACKUP_DIR:-${REPO_ROOT}/backups}"
RETENTION_DAYS="${RETENTION_DAYS:-30}"
DEPLOY_NAME="${DEPLOY_NAME:-deploy/edia}"
REMOTE_DEST="${REMOTE_DEST:-}"

mkdir -p "${BACKUP_DIR}"
STAMP="$(date +%Y-%m-%d_%H%M)"
OUT_FILE="${BACKUP_DIR}/edia-logs-${STAMP}.tar.gz"
TMP_FILE="${OUT_FILE}.tmp"

echo "[backup] Streaming /app/logs from ${DEPLOY_NAME} -> ${OUT_FILE} ..."
kubectl --kubeconfig "${KUBECONFIG_PATH}" exec "${DEPLOY_NAME}" -- tar -C /app/logs -czf - . > "${TMP_FILE}"

if ! tar -tzf "${TMP_FILE}" >/dev/null 2>&1; then
  rm -f "${TMP_FILE}"
  echo "[backup] ERROR: downloaded archive failed integrity verification." >&2
  exit 1
fi

mv "${TMP_FILE}" "${OUT_FILE}"
SIZE="$(du -h "${OUT_FILE}" | cut -f1)"
echo "[backup] OK: saved ${OUT_FILE} (${SIZE})"

if [ -n "${REMOTE_DEST}" ]; then
  REMOTE_HOST="${REMOTE_DEST%%:*}"
  REMOTE_PATH="${REMOTE_DEST#*:}"
  echo "[backup] Uploading ${OUT_FILE} -> ${REMOTE_DEST} ..."
  ssh "${REMOTE_HOST}" "mkdir -p ${REMOTE_PATH}"
  scp -q "${OUT_FILE}" "${REMOTE_DEST}"
  echo "[backup] OK: uploaded to ${REMOTE_DEST}"
fi

if [ "${RETENTION_DAYS}" -gt 0 ]; then
  find "${BACKUP_DIR}" -name 'edia-logs-*.tar.gz' -type f -mtime "+${RETENTION_DAYS}" -delete
fi
