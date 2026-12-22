#!/usr/bin/env bash
set -eu
job="$1"
pid="$2"
cd /data/private/s202411680443/nlp-clarification
export SSH_AUTH_SOCK=/home/s202411680443/.ssh/rivermind-migration-agent.sock
shell='ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -o IdentitiesOnly=yes -i /home/s202411680443/.ssh/id_ed25519_rivermind -p 30111'
host=root@zj01-ssh.gpuhome.cc
root=/root/rivermind-data/nlp-clarification
for ((i=0;i<120;i++)); do
  state=$($shell "$host" "cat '$root/results/$job/status.json' 2>/dev/null; if ! kill -0 $pid 2>/dev/null; then echo PROCESS_EXITED; fi") || { echo "SSH check failed, retrying"; sleep 30; continue; }
  if [[ "$state" == *'"phase": "complete"'* || "$state" == *PROCESS_EXITED* ]]; then
    mkdir -p results adapters
    rsync -a --no-owner --no-group --partial -e "$shell" "$host:$root/results/$job" results/
    rsync -a --no-owner --no-group --partial -e "$shell" "$host:$root/adapters/$job" adapters/
    echo "RUN_SYNCED $job"
    exit 0
  fi
  sleep 30
done
echo "Timed out waiting for job $job"
exit 1
