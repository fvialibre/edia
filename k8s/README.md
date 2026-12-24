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

EDIA automatically discovers live chat models from `https://litellm.ccad.unc.edu.ar/v1/models` every 5 minutes. To change preferred model order, TTL, or default workshop settings without rebuilding Docker, edit `k8s/configmap.yaml` and apply:

```bash
kubectl apply -f k8s/configmap.yaml
kubectl rollout restart deploy/edia
```

---

## 2. Automatic Release & Deploy Workflow (GitHub Actions -> CCAD)

Auto-deploy uses the repository secret `KUBECONFIG_EDIA` in **https://github.com/fvialibre/edia/settings/secrets/actions** (contents of `kubeconfig-edia.yaml`).

1. **Auto-deploy to Staging (push/merge to `master`)**:
   - Every push or merge to `master` builds `ghcr.io/fvialibre/edia:latest` and automatically rolls out `deploy/edia-staging` at https://staging.edia.kube.ccad.unc.edu.ar — without interrupting production.

2. **Auto-deploy to Production (push a `v*` tag)**:
   - Once verified on staging, tag `master` (e.g. `v1.0.1` for fixes, `v1.1.0` for features):
     ```bash
     git tag v1.0.1
     git push origin v1.0.1
     ```
   - GitHub Actions builds `ghcr.io/fvialibre/edia:v1.0.1` and automatically rolls out `deploy/edia` at https://app.edia.kube.ccad.unc.edu.ar.
   - **Instant rollback** from your laptop if anything goes wrong:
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
- **Back up logs on demand to your laptop:** `./scripts/backup_logs.sh`
- **Automatic nightly backup from CCAD -> `jupiterace.famaf.unc.edu.ar` (`k8s/backup-cronjob.yaml`):**
  Runs at 03:00 ART directly inside Kubernetes (nothing needs to run on `jupiterace`). One-time setup:
  ```bash
  # 1. Generate a dedicated SSH deploy key on your laptop
  ssh-keygen -t ed25519 -N "" -C "edia-ccad-backup" -f /tmp/edia_backup_key

  # 2. Authorize the public key on jupiterace
  ssh-copy-id -i /tmp/edia_backup_key.pub givetta@jupiterace.famaf.unc.edu.ar

  # 3. Capture jupiterace's host key and store both in Kubernetes Secret edia-backup-ssh
  ssh-keyscan -H jupiterace.famaf.unc.edu.ar > /tmp/jupiterace_known_hosts
  kubectl create secret generic edia-backup-ssh \
    --from-file=id_ed25519=/tmp/edia_backup_key \
    --from-file=known_hosts=/tmp/jupiterace_known_hosts \
    -n default --dry-run=client -o yaml | kubectl apply -f -
  rm -f /tmp/edia_backup_key /tmp/edia_backup_key.pub /tmp/jupiterace_known_hosts

  # 4. Enable the nightly CronJob and run one immediate test backup
  kubectl apply -f k8s/backup-cronjob.yaml
  kubectl create job --from=cronjob/edia-logs-backup edia-logs-backup-test
  kubectl logs -f job/edia-logs-backup-test
  ```
