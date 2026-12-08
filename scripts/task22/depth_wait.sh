#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")/.."
exec 9> task22/depth-wait.lock
flock -n 9
p=/root/autodl-tmp/fc/envs/fc310/bin/python
changed=''
bash run.sh task22/preflight22.py 2L-half
while :; do
    stamp=$(find task22/private/weights -maxdepth 1 -type f -name 'C2-E*.pt' -printf '%f %s %T@\n' 2>/dev/null | sort || true)
    if test -n "$stamp" && test "$stamp" != "$changed"; then
        changed=$stamp
        bash run.sh task22/depth.py curve
    fi
    branch=$("$p" -c 'from task22.registry import read,OUT; print(read(OUT/"depth-decision.json").get("branch","hold"))')
    case "$branch" in
        long) exit 0;;
        restore)
            bash run.sh task22/preflight22.py 2L-PFold 2L-NM0 2L-CoordLin 2L-lowLR
            exit 0;;
    esac
    sleep 60
done
