# Deploying Revert

Production is one Azure Linux VM that runs the backend with docker compose, plus the dashboard on Vercel. GitHub Actions tests every pull request, and on every push to `main` it builds the images and deploys them to the VM.

```
 Browser ──https──> Vercel (web/, Next.js)
    │
    └──https / wss──> <label>.<region>.cloudapp.azure.com   (Azure VM, Standard_B2s, 4 GiB)
                        Caddy :443 (Let's Encrypt) ──> api:8000
                        ingestor ─> Redpanda ─> worker ─> TimescaleDB <─ labeler
                        (only 22, 80 and 443 are open; nothing else is published)
```

| Piece | Where | Defined in |
|---|---|---|
| Images (base, ingestor, worker, labeler, api) | `ghcr.io/<owner>/revert-*` | `infra/docker/base.Dockerfile`, `services/*/Dockerfile` |
| Production stack | `/opt/revert` on the VM | `infra/docker-compose.prod.yml`, `infra/Caddyfile`, `infra/prod.env.example` |
| Deploy / backup scripts | `/opt/revert/*.sh` | `infra/scripts/deploy.sh`, `infra/scripts/backup.sh` |
| CI/CD | GitHub Actions | `.github/workflows/ci.yml` |
| Dashboard | Vercel | `web/vercel.json` |

What one deploy does (`deploy.sh <git sha>`): it pins the tag in `.env`, pulls the images, starts TimescaleDB and Redpanda, runs `alembic upgrade head` (the `migrate` one-shot), runs `up -d` for the services, reloads Caddy, and waits until the API is healthy. A failed migration stops the deploy while the previous release keeps running.

The steps below use these example names. Replace them everywhere:

| Placeholder | Example |
|---|---|
| resource group | `revert-rg` |
| region | `westeurope` |
| VM name | `revert-vm` |
| DNS name label (must be unique in the region) | `revert-api-ak` |
| resulting FQDN | `revert-api-ak.westeurope.cloudapp.azure.com` |
| admin user | `azureuser` |

---

## 1. Prerequisites (on your laptop)

- The [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) (`brew install azure-cli`), and `az login` against the subscription that has your credits.
- The [GitHub CLI](https://cli.github.com/) (`brew install gh`), and `gh auth login` as an admin of the repo.
- A Vercel account linked to your GitHub account.
- The contact email for the Wikimedia User-Agent (the same one as in your local `.env`).

```bash
az account show --query "{name:name, id:id}" -o table     # the right subscription?
# az account set --subscription "<name or id>"            # if not
```

## 2. Create the Azure VM

**Size: `Standard_B2s`** (2 vCPU, 4 GiB RAM, x86-64). The images are built for `linux/amd64`, so don't pick an ARM size such as `B2pts_v2`. If B2s is unavailable in your region, `Standard_B2as_v2` or `Standard_B2als_v2` (2 vCPU, 4 GiB, AMD) also work. The OS disk is 64 GB Standard SSD: 14 days of edits and scores, 7 days of Redpanda log, images and backups fit with room to spare.

```bash
RG=revert-rg
LOCATION=westeurope
VM=revert-vm
DNS_LABEL=revert-api-ak          # becomes $DNS_LABEL.$LOCATION.cloudapp.azure.com

# 1. Is the size offered here? (empty "Restrictions" column = yes)
az vm list-skus --location $LOCATION --size Standard_B2s --resource-type virtualMachines -o table

# 2. Admin SSH key (yours, not the CI one)
ssh-keygen -t ed25519 -f ~/.ssh/revert_admin -C revert-admin

# 3. Resource group + VM. The DNS name label gives the free FQDN, and
#    --nsg-rule SSH opens only port 22 for now.
az group create --name $RG --location $LOCATION

az vm create \
  --resource-group $RG \
  --name $VM \
  --image Ubuntu2404 \
  --size Standard_B2s \
  --admin-username azureuser \
  --authentication-type ssh \
  --ssh-key-values ~/.ssh/revert_admin.pub \
  --public-ip-sku Standard \
  --public-ip-address-allocation static \
  --public-ip-address-dns-name $DNS_LABEL \
  --os-disk-size-gb 64 \
  --storage-sku StandardSSD_LRS \
  --nsg-rule SSH

# 4. Open 80 + 443 (TCP). Caddy needs 80 for the ACME HTTP challenge and the
#    http->https redirect.
az network nsg rule create \
  --resource-group $RG \
  --nsg-name ${VM}NSG \
  --name allow-http-https \
  --priority 1010 \
  --direction Inbound --access Allow --protocol Tcp \
  --source-address-prefixes Internet \
  --destination-port-ranges 80 443

# 5. Check: exactly two rules, default-allow-ssh (22) and allow-http-https (80, 443).
#    Everything else inbound is denied by Azure's built-in DenyAllInBound.
az network nsg rule list --resource-group $RG --nsg-name ${VM}NSG \
  --query "[].{name:name, priority:priority, port:destinationPortRange, ports:join(',', destinationPortRanges)}" -o table

# 6. The FQDN, which you'll use everywhere below
FQDN=$(az network public-ip show --resource-group $RG --name ${VM}PublicIP --query dnsSettings.fqdn -o tsv)
echo $FQDN
```

Port 22 stays open to the internet because GitHub-hosted runners deploy from changing IP addresses. Only key authentication is enabled (Azure turns off password login when you create the VM with `--authentication-type ssh`).

> **Portal instead of CLI:** Create a resource → Virtual machine → Ubuntu Server 24.04 LTS, size **B2s**, SSH public key, inbound ports **SSH (22)**. On the Disks tab, set the OS disk to 64 GiB Standard SSD. After creation, go to the VM → Networking → Add inbound port rule and add TCP 80 and 443 from Internet. Then go to the VM → Overview → DNS name → Configure, set the DNS name label, and make the IP static.
>
> If `az vm create` fails with `RequestDisallowedByAzure` / `SkuNotAvailable` (common on Azure for Students), your subscription doesn't allow that region or size. Try another region (`eastus`, `northeurope`, `swedencentral`, …).

## 3. Prepare the VM: Docker, swap, folders

```bash
ssh -i ~/.ssh/revert_admin azureuser@$FQDN
```

On the VM:

```bash
# Updates (unattended-upgrades is already on in Ubuntu cloud images)
sudo apt-get update && sudo apt-get -y upgrade

# Docker Engine + compose plugin from Docker's apt repository
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker azureuser

# 2 GB swap: headroom for a training run on a 4 GiB machine
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/99-revert.conf
sudo sysctl --system > /dev/null

# App folder
sudo install -d -o azureuser -g azureuser -m 750 /opt/revert /opt/revert/backups

# Log out and back in so the docker group applies, then:
exit
```

```bash
ssh -i ~/.ssh/revert_admin azureuser@$FQDN 'docker version --format "{{.Server.Version}}" && docker compose version && free -h'
```

## 4. Secrets

### 4a. On the VM: `/opt/revert/.env`

This file never leaves the VM. Copy the template from your laptop:

```bash
scp -i ~/.ssh/revert_admin infra/prod.env.example azureuser@$FQDN:/opt/revert/.env
ssh -i ~/.ssh/revert_admin azureuser@$FQDN 'chmod 600 /opt/revert/.env'
```

Generate the secrets (on either machine) and paste them in:

```bash
openssl rand -hex 24        # POSTGRES_PASSWORD (hex: it goes into a URL)
openssl rand -base64 48     # REVERT_API__JWT_SECRET
```

Then edit `/opt/revert/.env` on the VM (`nano /opt/revert/.env`):

| Variable | Value |
|---|---|
| `REVERT_IMAGE_PREFIX` | `ghcr.io/<your github user, lowercase>/revert`, e.g. `ghcr.io/anngadkhuranaa/revert` |
| `REVERT_IMAGE_TAG` | leave `latest`; every deploy rewrites it to the git SHA |
| `API_DOMAIN` | the FQDN from step 2 |
| `ACME_EMAIL` | your email (Let's Encrypt expiry notices) |
| `POSTGRES_PASSWORD` | the hex value |
| `REVERT_WIKIMEDIA__CONTACT_EMAIL` | your contact email (sent in the Wikimedia User-Agent) |
| `REVERT_API__JWT_SECRET` | the base64 value |
| `REVERT_API__CORS_ORIGINS` | `["https://<project>.vercel.app"]`. Fill this in after step 6; a placeholder is fine until then |

Set `POSTGRES_PASSWORD` **before the first deploy**. Postgres only reads it when it creates the volume. Changing it later means `ALTER USER revert PASSWORD '...'` inside the database as well.

### 4b. In GitHub: the deploy key, host key and variables

CI logs in with its own SSH key, so your admin key never goes to GitHub.

```bash
# Deploy key for GitHub Actions
ssh-keygen -t ed25519 -f ~/.ssh/revert_deploy -N "" -C github-actions-deploy
cat ~/.ssh/revert_deploy.pub | ssh -i ~/.ssh/revert_admin azureuser@$FQDN 'cat >> ~/.ssh/authorized_keys'

# Pinned host key. Compare the two fingerprints: they must be identical.
ssh-keyscan -t ed25519 $FQDN 2>/dev/null > /tmp/revert_known_hosts
ssh-keygen -lf /tmp/revert_known_hosts
ssh -i ~/.ssh/revert_admin azureuser@$FQDN 'ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub'

# Environment "production" + its secrets
gh api -X PUT "repos/{owner}/{repo}/environments/production" > /dev/null
gh secret set VM_HOST            --env production --body "$FQDN"
gh secret set VM_USER            --env production --body azureuser
gh secret set VM_SSH_KEY         --env production < ~/.ssh/revert_deploy
gh secret set VM_SSH_KNOWN_HOSTS --env production < /tmp/revert_known_hosts

# Repository variables. DEPLOY_ENABLED switches the deploy job on.
gh variable set API_DOMAIN     --body "$FQDN"
gh variable set DEPLOY_ENABLED --body true
```

No registry secret is needed. CI pushes to ghcr.io with the job's `GITHUB_TOKEN`, and the deploy job hands that token to the VM for one `docker login` that ends with `docker logout`. The packages are private and linked to the repo, which gives the repo's workflows pull access.

Optional: in GitHub → Settings → Environments → production → Deployment branches, choose "Selected branches" and add `main`.

## 5. First deploy

Do steps 2–4 first. Then either push a commit to `main`, or start the run by hand:

```bash
gh workflow run CI --ref main
gh run watch
```

The run goes `python` + `web` → `base-image` → 4 `service-images` → `deploy`. The deploy job copies `docker-compose.prod.yml`, `Caddyfile`, `deploy.sh` and `backup.sh` to `/opt/revert` and runs `deploy.sh <sha>`. On the first run, Caddy gets the certificate within a few seconds of starting.

Check it:

```bash
curl https://$FQDN/healthz                       # {"status":"ok","version":"0.1"}
curl -s https://$FQDN/api/health/system | head -c 400; echo
curl -s -o /dev/null -w '%{http_code}\n' https://$FQDN/metrics   # 404 (internal only)
```

Then, on the VM (`cd /opt/revert`):

```bash
alias dc='docker compose -f /opt/revert/docker-compose.prod.yml'   # add to ~/.bashrc
dc ps                                     # everything "Up (healthy)", migrate "Exited (0)"
dc logs --tail 50 ingestor worker         # edits flowing

# Reviewer accounts (prints generated passwords once; store them)
dc exec api python -m api.seed
```

**First model (optional).** Until a model is promoted, the worker scores with rules-v0. To train on the VM, copy the bootstrap dataset you built locally into the API's data volume, then press "Train" on the Model page (as a reviewer) or run the script directly:

```bash
# laptop
scp -i ~/.ssh/revert_admin data/bootstrap/dataset.parquet azureuser@$FQDN:/tmp/
# VM
dc exec api mkdir -p /app/data/bootstrap
dc cp /tmp/dataset.parquet api:/app/data/bootstrap/dataset.parquet
dc exec -u 0 api chown -R revert:revert /app/data/bootstrap
dc exec api python ml/retrain.py         # or POST /api/models/train from the dashboard
```

`ml/retrain.py` trains Stage 1, then Stage 2 on top of it (the promotion gate runs on the two-stage model), then benchmarks the active model against Lift Wing. The first run downloads revision texts for Stage 2 (~700 requests, ~30 min for the 310k-row set); the diffs and Lift Wing answers are cached under `/app/data` (`stage2/`, `benchmark/`) on the `api_data` volume, so later runs only fetch new edits. After that, the API retrains on its own once the newest model is `REVERT_API__RETRAIN_INTERVAL_DAYS` (7) old; the Model page shows when the next run is due.

With the 310k-row bootstrap set, a run peaks at about 0.55 GB in the API container (the limit is 1.25 GB). The worker picks up a promoted model within `REVERT_WORKER__MODEL_POLL_SECONDS` (30 s).

**Manual deploy without CI** (e.g. to debug the VM before GitHub is set up):

```bash
scp -i ~/.ssh/revert_admin infra/docker-compose.prod.yml infra/Caddyfile infra/scripts/*.sh azureuser@$FQDN:/opt/revert/
# VM: a classic PAT with only read:packages
echo <PAT> | docker login ghcr.io -u <github-user> --password-stdin
/opt/revert/deploy.sh latest      # or a specific git SHA
docker logout ghcr.io
```

## 6. Dashboard on Vercel

1. vercel.com → **Add New… → Project** → import the GitHub repo.
2. **Root Directory: `web`**. Vercel detects Next.js; `web/vercel.json` pins `npm ci` / `npm run build`, and it skips the build when a push doesn't touch `web/`.
3. **Environment Variables:** `NEXT_PUBLIC_API_URL` = `https://<FQDN>` (no trailing slash), for Production (and Preview if you want previews to work, see below).
4. **Deploy.** Note the production domain, e.g. `https://revert-xyz.vercel.app`.
5. Allow that origin on the API. On the VM:
   ```bash
   sed -i 's#^REVERT_API__CORS_ORIGINS=.*#REVERT_API__CORS_ORIGINS=["https://revert-xyz.vercel.app"]#' /opt/revert/.env
   dc up -d api
   ```

CLI alternative: `cd web && npx vercel link && npx vercel env add NEXT_PUBLIC_API_URL production && npx vercel --prod`.

Notes:
- `NEXT_PUBLIC_API_URL` is inlined at **build** time. After you change it, redeploy (Deployments → ⋯ → Redeploy). A production build fails on purpose if the variable is missing or isn't `https://` (`web/next.config.ts`). Otherwise the site would quietly call `http://localhost:8000`, or be blocked as mixed content.
- Preview deployments have their own `*.vercel.app` URLs. The API's CORS list is exact-match, so previews can't call the API unless you add their origin to `REVERT_API__CORS_ORIGINS`.

## 7. Backups

`backup.sh` dumps the data that can't be rebuilt: `labels`, `model_versions`, `training_examples`, plus `reviewers` (which `labels.reviewer_id` points to). It uses `pg_dump --format=custom`, checks that `pg_restore --list` can read the dump, and keeps 14 days. Raw edits and scores are left out on purpose: they expire after 14 days and come from a replayable public stream.

Install the nightly job (03:30 UTC) on the VM:

```bash
sudo tee /etc/cron.d/revert-backup > /dev/null <<'EOF'
30 3 * * * azureuser /opt/revert/backup.sh >> /opt/revert/backups/backup.log 2>&1
EOF
/opt/revert/backup.sh                 # run once now: "backup ok: /opt/revert/backups/revert-....dump"
```

These dumps sit on the VM's own disk. They protect against a bad migration or bad data, not against losing the VM. Copy them off now and then:

```bash
rsync -av -e "ssh -i ~/.ssh/revert_admin" azureuser@$FQDN:/opt/revert/backups/ ./backups-prod/
```

**Restore** into the running, migrated database. This replaces the contents of those four tables:

```bash
cd /opt/revert
dc stop ingestor worker labeler api
dc exec -T timescaledb sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "TRUNCATE labels, model_versions, training_examples, reviewers RESTART IDENTITY"'
dc exec -T timescaledb sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --data-only --no-owner --exit-on-error' < backups/revert-YYYYMMDDTHHMMSSZ.dump
dc up -d
```

The sequences (`labels_id_seq`, `reviewers_id_seq`) are restored with the data.

## 8. Day to day

| Task | Command (on the VM, `dc` alias from step 5) |
|---|---|
| Status, health | `dc ps` |
| Logs | `dc logs -f --tail 100 worker` (JSON lines; each service keeps 3 × 10 MB) |
| Memory | `docker stats --no-stream` |
| Disk | `df -h /` and `docker system df` |
| Restart one service | `dc restart labeler` |
| Change a setting | edit `/opt/revert/.env`, then `dc up -d` (recreates what changed) |
| Roll back | re-run the `deploy` job of an earlier successful run in GitHub Actions, or `deploy.sh <older-sha>` after a `docker login ghcr.io`. The schema is **not** rolled back |
| Pause deploys | `gh variable set DEPLOY_ENABLED --body false` |
| Redpanda | `dc exec redpanda rpk group describe scorers` (consumer lag) |
| psql | `dc exec timescaledb sh -c 'psql -U "$POSTGRES_USER" "$POSTGRES_DB"'` |

Memory limits per container (`docker-compose.prod.yml`): TimescaleDB 1 GB, Redpanda 768 MB (512 MB for Redpanda itself), API 1.25 GB (includes a training run), worker 512 MB, labeler 256 MB, ingestor 192 MB, Caddy 128 MB. Measured at steady state, the stack uses about 0.5–1 GB, depending on how much the database has cached.

## 9. Checking the Azure cost

**Before creating anything:** open the [Azure pricing calculator](https://azure.microsoft.com/pricing/calculator/) and add:
1. *Virtual Machines*: your region, Linux, Ubuntu, **B2s**, pay as you go, 730 hours/month.
2. *Managed Disks*: Standard SSD, LRS, **E6 (64 GiB)**, 1 disk.
3. *IP Addresses*: Standard, static, 1 IPv4.

Bandwidth out is small: the API serves JSON, the first 100 GB/month are free, and EventStreams traffic is inbound. As of writing, the total is roughly US$35–45/month, nearly all of it the B2s compute. Check the calculator for your region, since prices differ between regions.

**After it's running:**

- **Cost so far and forecast:** Portal → **Cost Management** → **Cost analysis**. Set the scope to the `revert-rg` resource group, then choose the view "Accumulated costs" (the forecast line is the month-end estimate) or "Cost by resource". Costs show up 8–24 h late.
- **Credits left:** for Azure for Students, Portal → **Education** → Overview ("Credits remaining"). For a free-trial or sponsorship subscription, Portal → **Cost Management + Billing** → your subscription → **Azure credits**.
- **Budget alert:** Cost Management → **Budgets** → Add. Set the scope to `revert-rg`, choose a monthly amount, and add alerts at 80 % and 100 % (actual) plus 100 % (forecast) to your email.
- **CLI view** (may be empty for some offer types; then use the portal):
  ```bash
  az consumption usage list --start-date 2026-12-01 --end-date 2026-12-31 \
    --query "[?contains(instanceId, 'revert-rg')].{resource:instanceName, cost:pretaxCost, currency:currency}" -o table
  ```

**Spending less:**
- `az vm deallocate -g revert-rg -n revert-vm` stops the compute charges. The disk and the static IP are still billed, and ingestion stops. `az vm start -g revert-rg -n revert-vm` resumes it, and the ingestor continues from its cursor if EventStreams still has those events.
- `az group delete -n revert-rg` deletes everything, including the data. Download a backup first.
