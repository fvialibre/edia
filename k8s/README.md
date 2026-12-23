# Deploying & Operating EDIA on CCAD UNC Kubernetes

- **Production:** https://app.edia.kube.ccad.unc.edu.ar (pinned to semantic version tags like `v1.0.0`)
- **Admin Dashboard:** https://app.edia.kube.ccad.unc.edu.ar/admin (HTTP Basic Auth from `edia-secrets`, served on dedicated port `7861`)
- **Staging:** https://staging.edia.kube.ccad.unc.edu.ar (tracks `:latest`, isolated `logs-staging`, read-only shared datasets)

All commands assume you are in the repository root. For convenience:

```bash
export KUBECONFIG="$(pwd)/kubeconfig-edia.yaml"
```

---

## 1. Secrets & Configuration

Update API keys from `.env` (never commit `.env` or `kubeconfig-edia.yaml`):

```bash
kubectl create secret generic edia-secrets \
  --from-env-file=.env \
  -n default --dry-run=client -o yaml | kubectl apply -f -
```

Set or rotate `/admin` dashboard credentials on the existing secret (then restart pods):

```bash
kubectl patch secret edia-secrets -n default --type=merge \
  -p '{"stringData":{"ADMIN_USERNAME":"admin","ADMIN_PASSWORD":"<choose-strong-password>"}}'
kubectl rollout restart deploy/edia deploy/edia-staging
```

EDIA automatically discovers live chat models from `https://chat.ccad.unc.edu.ar/api/models` every 5 minutes. To change preferred model order, TTL, or default workshop settings without rebuilding Docker, edit `k8s/configmap.yaml` and apply:

```bash
kubectl apply -f k8s/configmap.yaml
kubectl rollout restart deploy/edia
```

---

## 2. Release & Deploy Workflow (GitHub Actions -> CCAD)

1. **Test on Staging (`:latest`)**:
   - Every push/merge to `master` runs `.github/workflows/docker-publish.yml` on GitHub Actions and publishes `ghcr.io/fvialibre/edia:latest`.
   - Pull the latest build into staging:
     ```bash
     kubectl rollout restart deploy/edia-staging
     kubectl rollout status deploy/edia-staging
     ```
   - Verify at https://staging.edia.kube.ccad.unc.edu.ar.

2. **Promote to Production (Semantic Version Tag)**:
   - Tag the verified commit on `master` (e.g., `v1.0.0`, `v1.0.1` for fixes, `v1.1.0` for features):
     ```bash
     git tag v1.0.0
     git push origin v1.0.0
     ```
   - Wait ~1–2 minutes for GitHub Actions to publish `ghcr.io/fvialibre/edia:v1.0.0`.
   - Deploy to production:
     ```bash
     kubectl set image deploy/edia edia=ghcr.io/fvialibre/edia:v1.0.0
     kubectl rollout status deploy/edia
     ```
   - **Instant rollback** if anything goes wrong:
     ```bash
     kubectl rollout undo deploy/edia
     ```

---

## 3. Day-2 Workshop Operations

- **Check cluster & TLS status:** `./scripts/status.sh`
- **Pre-workshop CCAD model check:** `kubectl exec deploy/edia -- python scripts/check_models.py`
- **Live Clinical Dashboard (read-only):** `./scripts/watch_clinical.sh`
- **Clear expired/all clinical assignments from CLI:** `kubectl exec deploy/edia -- python workshop_dashboard.py --clear-expired` (or `--clear`)
- **Live app logs (inotify-safe):** `./scripts/watch_logs.sh`
- **Back up logs to your machine/backup server:** `./scripts/backup_logs.sh`
  - Cron example for nightly 03:00 backups (30-day retention):
    ```cron
    0 3 * * * KUBECONFIG=/path/to/kubeconfig-edia.yaml BACKUP_DIR=/backups/edia /path/to/scripts/backup_logs.sh
    ```
