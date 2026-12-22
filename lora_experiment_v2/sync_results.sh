#!/usr/bin/env bash
set -u
cd /data/private/s202411680443/nlp-clarification || exit 1
export SSH_AUTH_SOCK=$HOME/.ssh/rivermind-migration-agent.sock
run=20261221-lora-sft-v2
remote=root@zj01-ssh.gpuhome.cc
path=/root/rivermind-data/nlp-clarification
key="$HOME/.ssh/id_ed25519_rivermind"
ssh_args=(-o BatchMode=yes -o ConnectTimeout=10 -i "$key" -p 30111)
rsync_shell="ssh -o BatchMode=yes -o ConnectTimeout=10 -i $key -p 30111"
mkdir -p "results/$run" "adapters/$run"
for ((attempt=0; attempt<120; attempt++)); do
    status=$(ssh "${ssh_args[@]}" "$remote" "cat $path/results/$run/status.json 2>/dev/null" 2>/dev/null || true)
    rsync -az --exclude='*.tmp' -e "$rsync_shell" "$remote:$path/results/$run/" "results/$run/" || true
    rsync -az --exclude='*.pending-*' -e "$rsync_shell" "$remote:$path/adapters/$run/" "adapters/$run/" || true
    if [[ $status == *'"phase": "complete"'* ]]; then
        rsync -az --exclude='*.tmp' -e "$rsync_shell" "$remote:$path/results/$run/" "results/$run/" && rsync -az --exclude='*.pending-*' -e "$rsync_shell" "$remote:$path/adapters/$run/" "adapters/$run/" && echo "Complete; final sync verified" && exit 0
    fi
    sleep 45
done
exit 1