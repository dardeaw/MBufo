#!/usr/bin/env bash
set -euo pipefail

SERVER_PID="${1:?missing SERVER_PID}"
REPO_DIR="${2:?missing REPO_DIR}"
STATUS_FILE="${3:?missing STATUS_FILE}"
LOG_FILE="${4:?missing LOG_FILE}"
MAPPING_CACHE="${5:?missing MAPPING_CACHE}"

# Fetch by URL: a plain `git clone` names this repository `origin`, developer
# checkouts may call it anything. Matches kGithubTagsUrl in admin_ops.cpp.
UPDATE_URL="${MBUFO_UPDATE_URL:-https://github.com/dardeaw/MBufo.git}"
UPDATE_REF="refs/mbufo-update/main"

# Resolve the running binary now: the build step below replaces it, after which
# /proc/PID/exe names a deleted file.
SERVER_EXE="$(readlink -f "/proc/${SERVER_PID}/exe" 2>/dev/null || true)"

# The configured repo may be a stale worktree that no longer exists
# (e.g. gufo-final2 was removed during worktree cleanup). Fall back
# to the main checkout instead of failing later with a confusing error.
if [ ! -e "${REPO_DIR}/.git" ]; then
  echo "[self-update] WARNING: ${REPO_DIR} is not a git checkout; falling back to ${HOME}/git/gufo"
  REPO_DIR="${HOME}/git/gufo"
fi

mkdir -p "$(dirname "$STATUS_FILE")" "$(dirname "$LOG_FILE")" "$(dirname "$MAPPING_CACHE")"
exec >>"$LOG_FILE" 2>&1

STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RUNNING_BEFORE="$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
TARGET_SHA="$RUNNING_BEFORE"

write_status() {
  local phase="$1"
  local msg="$2"
  local err="${3:-}"
  python3 - "$STATUS_FILE" "$phase" "$RUNNING_BEFORE" "$TARGET_SHA" "$msg" "$err" "$STARTED_AT" <<'PY'
import json, os, sys, time
sf, phase, rbefore, tsha, msg, err, started = sys.argv[1:8]
obj = {
    "phase": phase,
    "active": phase in ("fetching", "building", "restarting"),
    "running_before": rbefore,
    "target_sha": tsha,
    "message": msg,
    "error": err,
    "started_at": started,
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
tmp = sf + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(obj, f, ensure_ascii=False, indent=2)
os.replace(tmp, sf)
PY
}

on_err() {
  local line="$1"
  echo "[self-update] FAILED at line $line"
  if [ -f "$REPO_DIR/build/release/mbufo.prev" ] && [ ! -f "$REPO_DIR/build/release/mbufo" ]; then
    mv -f "$REPO_DIR/build/release/mbufo.prev" "$REPO_DIR/build/release/mbufo" || true
  fi
  write_status "failed" "Update aborted cleanly; running server was left untouched." "Self-update failed at line $line (see $LOG_FILE)"
  exit 1
}
trap 'on_err $LINENO' ERR

echo "========================================"
echo "[self-update] started at $STARTED_AT (pid=$SERVER_PID, repo=$REPO_DIR)"

# Version recorded in version.txt at a commit (empty when absent).
version_at() {
  git show "$1:version.txt" 2>/dev/null | tr -d ' \t\r\n' || true
}

# True when a systemd unit (system or user) runs the server as its main process.
is_service_main_process() {
  local unit scope
  unit="$(sed -n 's#^0::.*/##p' "/proc/${SERVER_PID}/cgroup" 2>/dev/null || true)"
  [[ "$unit" == *.service ]] || return 1
  for scope in --system --user; do
    if [ "$(systemctl "$scope" show -p MainPID --value "$unit" 2>/dev/null || true)" = "$SERVER_PID" ]; then
      return 0
    fi
  done
  return 1
}

write_status "fetching" "Fetching latest release tag and main branch from GitHub..."
cd "$REPO_DIR"
# NOTE: --force is required. Release tags may be re-cut after history
# rewrites, so local tags can point at stale objects; without --force the
# fetch is rejected ('would clobber existing tag') and the non-zero exit
# aborts the whole update.
git fetch "$UPDATE_URL" "+refs/heads/main:${UPDATE_REF}" --tags --force
# Releases are vX.Y.Z tags on main. Older mbufo-vX.Y.Z tags are retired, and
# tags outside main may come from upstream or an unmerged branch.
LATEST_TAG="$(git tag --list 'v*' --merged "$UPDATE_REF" --sort=-v:refname |
  grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | head -n 1 || true)"
RELEASE_SHA="$(git rev-parse "${LATEST_TAG:-$UPDATE_REF}^{commit}")"
RELEASE_NAME="${LATEST_TAG:-main}"
echo "[self-update] latest release: $RELEASE_NAME ($RELEASE_SHA)"

if ! git diff-index --quiet HEAD --; then
  echo "[self-update] local repo has uncommitted changes to tracked files"
  write_status "failed" "Update aborted: local repo has uncommitted changes." "git working tree dirty"
  exit 1
fi

if git merge-base --is-ancestor "$RELEASE_SHA" HEAD; then
  # Already contains the release: rebuild the checkout as it is, so an old
  # binary beside newer sources still gets updated.
  echo "[self-update] checkout already contains $RELEASE_NAME; rebuilding it"
elif ! git merge --ff-only "$RELEASE_SHA" 2>/dev/null; then
  HEAD_VERSION="$(version_at HEAD)"
  RELEASE_VERSION="$(version_at "$RELEASE_SHA")"
  NEWEST="$(printf '%s\n' "$HEAD_VERSION" "$RELEASE_VERSION" | sort -V | tail -n 1)"
  if [ "$HEAD_VERSION" = "$RELEASE_VERSION" ] || [ "$NEWEST" != "$RELEASE_VERSION" ]; then
    echo "[self-update] refusing to replace diverged $HEAD_VERSION with $RELEASE_VERSION"
    write_status "failed" "Update aborted: the checkout has its own commits and $RELEASE_NAME is not newer." "local checkout diverged from $RELEASE_NAME"
    exit 1
  fi
  echo "[self-update] fast-forward not possible from $RUNNING_BEFORE; checking out $RELEASE_NAME"
  git checkout --detach "$RELEASE_SHA"
fi
TARGET_SHA="$(git rev-parse HEAD)"

if [ -f "$REPO_DIR/model_mapping.json" ]; then
  cp -f "$REPO_DIR/model_mapping.json" "$MAPPING_CACHE.tmp"
  mv -f "$MAPPING_CACHE.tmp" "$MAPPING_CACHE"
fi

write_status "building" "Rebuilding release binary (mbufo)..."
mkdir -p "$REPO_DIR/build/release"
if [ -f "$REPO_DIR/build/release/mbufo" ]; then
  cp -f "$REPO_DIR/build/release/mbufo" "$REPO_DIR/build/release/mbufo.bak"
  mv -f "$REPO_DIR/build/release/mbufo" "$REPO_DIR/build/release/mbufo.prev"
fi

if ! cmake --build "$REPO_DIR/build/release" --target mbufo -j 4; then
  echo "[self-update] cmake --build failed; rolling back previous binary"
  if [ -f "$REPO_DIR/build/release/mbufo.prev" ]; then
    mv -f "$REPO_DIR/build/release/mbufo.prev" "$REPO_DIR/build/release/mbufo"
  fi
  rm -f "$REPO_DIR/build/release/mbufo.bak"
  write_status "failed" "Build failed; rolled back previous binary without stopping running server." "cmake --build failed (see $LOG_FILE)"
  exit 1
fi

rm -f "$REPO_DIR/build/release/mbufo.prev" "$REPO_DIR/build/release/mbufo.bak"

# Deploy: the service runs from a versioned binary behind the `mbufo`
# symlink (systemd ExecStart), NOT from build/release. Without this
# step a "successful" update would restart the OLD binary.
DEPLOY_VER="$(tr -d ' \t\r\n' < "$REPO_DIR/version.txt")"
DEPLOY_SHORT="${TARGET_SHA:0:8}"
DEPLOY_DIR="$(dirname "${SERVER_EXE:-${HOME}/mbufo-prod/mbufo}")"
DEPLOY_NAME="mbufo-v${DEPLOY_VER}-${DEPLOY_SHORT}"
if [ "$DEPLOY_DIR" = "$(readlink -f "$REPO_DIR/build/release")" ]; then
  # The server runs straight from the build tree, as in the README.
  echo "[self-update] server runs from the build tree; nothing to deploy"
else
  echo "[self-update] deploying $REPO_DIR/build/release/mbufo -> $DEPLOY_DIR/$DEPLOY_NAME"
  install -m 0755 "$REPO_DIR/build/release/mbufo" "$DEPLOY_DIR/$DEPLOY_NAME"
  ln -sfn "$DEPLOY_NAME" "$DEPLOY_DIR/mbufo"
fi

# Only a service manager brings the server back after it is stopped. Started
# by hand, it keeps serving until the user restarts it.
if ! is_service_main_process; then
  echo "[self-update] server is not a systemd service; leaving it running"
  write_status "failed" "Built v${DEPLOY_VER}; the running server was left untouched." "v${DEPLOY_VER} is built. Restart mbufo by hand to use it (it is not running as a systemd service)."
  exit 0
fi

write_status "restarting" "Build succeeded. Restarting mbufo service..."
sleep 1

if kill -0 "$SERVER_PID" 2>/dev/null; then
  kill -TERM "$SERVER_PID" || true
fi

HEALTH_PORT=$(python3 - <<'PY' 2>/dev/null || echo 8741
import json, os
cfg = os.environ.get("MBUFO_CONFIG_FILE", os.path.expanduser("~/.config/mbufo/server_config.json"))
try:
    with open(cfg, "r", encoding="utf-8") as f:
        p = int(json.load(f).get("port", 8741))
    print(p if 1 <= p <= 65535 else 8741)
except Exception:
    print(8741)
PY
)
for i in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:${HEALTH_PORT}/health" >/dev/null 2>&1; then
    write_status "completed" "Server updated to ${TARGET_SHA:0:8} and restarted cleanly."
    echo "[self-update] completed at $(date -u +%Y-%m-%dT%H:%M:%SZ) port=${HEALTH_PORT}"
    exit 0
  fi
  sleep 2
done

write_status "failed" "Restart timed out waiting for :${HEALTH_PORT}/health" "Health check timeout after restart"
exit 1
