#!/usr/bin/env bash
# Round 3 (2026-11-15): a labeller sends its results straight to the base over the private network,
# so no PC has to stay awake to relay them (relay_shards.sh does the same through the PC). Runs on
# the labeller once its labelling has ended, in the same tmux session:
#   scripts/cloud_labelling/push_shard.sh <base private IP> <labeller index>
# The results (no videos or images) land on the base in round-<n>-shards/<i>, with .complete written
# last, which run_round2.sh after-label (AITHNE_EXTRA_SHARDS) waits for. The archive is checked by
# SHA256 on the base before it is unpacked. Needs ~/.ssh/aithne-shard, a key the base accepts from
# the private network only, and the base's host key in ~/.ssh/known_hosts. Retries for
# AITHNE_PUSH_MINUTES (40); sets a shutdown guard first and re-arms it for 10 minutes when done.
set -uo pipefail

BASE="${1:-}"
INDEX="${2:-}"
if [[ -z "$BASE" || ! "$INDEX" =~ ^[1-9][0-9]*$ ]]; then
  echo "usage: $0 <base private IP> <labeller index from 1>" >&2; exit 2
fi
ROUND="${AITHNE_ROUND:-3}"
KEY="${AITHNE_PUSH_KEY:-$HOME/.ssh/aithne-shard}"
MINUTES="${AITHNE_PUSH_MINUTES:-40}"
ROUNDS="aithne/data/outputs/smartbay-rounds"  # Under the user's home, on both instances
SSH=(ssh -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=20 -o BatchMode=yes -i "$KEY")
SCP=(scp -q -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=20 -o BatchMode=yes -i "$KEY")
log() { echo "$(date -u +%FT%TZ) $*"; }

sudo shutdown -h "+$((MINUTES + 15))"
trap 'sudo shutdown -h +10; log "guard re-armed: the instance stops in 10 minutes"' EXIT

ARCHIVE="$HOME/shard-$INDEX.tgz"
cd "$HOME/$ROUNDS" || exit 1
tar czf "$ARCHIVE" --exclude='*.mp4' --exclude='*.jpg' --exclude='*.png' --exclude='*.part' --exclude='*.tmp' \
  --exclude='*.lock' --exclude="round-$ROUND/logs" "round-$ROUND" || { log "packing failed"; exit 1; }
SHA="$(sha256sum "$ARCHIVE" | cut -d' ' -f1)"
log "packed round-$ROUND as $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1), SHA256 $SHA)"

deadline=$((SECONDS + MINUTES * 60))
while :; do
  if "${SCP[@]}" "$ARCHIVE" "ubuntu@$BASE:shard-$INDEX.tgz" && "${SSH[@]}" "ubuntu@$BASE" "set -e
echo '$SHA  shard-$INDEX.tgz' | sha256sum --quiet -c -
d=~/$ROUNDS/round-$ROUND-shards; rm -rf \"\$d/$INDEX.part\"; mkdir -p \"\$d/$INDEX.part\"
tar xzf shard-$INDEX.tgz -C \"\$d/$INDEX.part\" --strip-components=1; test -f \"\$d/$INDEX.part/journal.json\"
rm -rf \"\$d/$INDEX\"; mv -T \"\$d/$INDEX.part\" \"\$d/$INDEX\"; touch \"\$d/$INDEX/.complete\""; then
    log "results on the base in round-$ROUND-shards/$INDEX (SHA256 $SHA)"
    exit 0
  fi
  if ((SECONDS > deadline)); then
    log "giving up after $MINUTES minutes: the base never took the results; $ARCHIVE stays here"
    exit 1
  fi
  log "push failed; retrying in 60 s"
  sleep 60
done
