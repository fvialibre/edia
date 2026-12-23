#!/usr/bin/env bash
# Snapshot of CCAD EDIA pods, storage usage, and HTTPS certificate expiry.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
KUBECONFIG_PATH="${KUBECONFIG:-${REPO_ROOT}/kubeconfig-edia.yaml}"

echo "=== Pods, PVCs, Services, Ingresses ==="
kubectl --kubeconfig "${KUBECONFIG_PATH}" get pods,pvc,svc,ingress -n default

echo ""
echo "=== Production Pod Storage ==="
kubectl --kubeconfig "${KUBECONFIG_PATH}" exec deploy/edia -- sh -c 'du -sh /app/logs /app/data/cvqa_full_dataset /app/data/dollar_street && df -h /app/logs' || true

echo ""
echo "=== TLS Certificate Expiry ==="
for host in app.edia.kube.ccad.unc.edu.ar staging.edia.kube.ccad.unc.edu.ar; do
  expiry=$(echo | openssl s_client -servername "${host}" -connect "${host}:443" 2>/dev/null | openssl x509 -noout -enddate 2>/dev/null || echo "not ready")
  printf "  %-38s %s\n" "${host}" "${expiry}"
done
