set -eu
cd /root/autodl-tmp/fc/runs/nov24
exec 9>b1.lock;flock 9
for action in flat true perm report; do
 echo "$action" > b1.state
 case "$action" in
 perm) for i in $(seq 0 199); do for t in asd adhd sz_cobre sz_ucla sz_pooled; do echo "$t perm $i"; done; done;;
 *) for t in asd adhd sz_cobre sz_ucla sz_pooled; do echo "$t $action"; done;;
 esac | xargs -P3 -n$(test "$action" = perm && echo 3 || echo 2) bash -ec 'bash code/probe.sh probes "$@"' worker
done
echo complete > b1.state
