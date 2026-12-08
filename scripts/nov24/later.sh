set -eu
cd /root/autodl-tmp/fc/runs/nov24
exec 8>later.lock;flock -n 8 || exit 0
# Earlier B2, if already launched, is the same private experiment.
while pgrep -f '^python -u /root/autodl-tmp/fc/runs/nov24/code/other.py B2$' >/dev/null; do sleep 30; done
go(){ tag=$1; shift; if "$@" >>"logs/$tag.log" 2>&1; then echo complete > "$tag.state"; else echo failed > "$tag.state"; fi; }
go B2 bash code/probe.sh other B2
for t in asd adhd sz_cobre sz_ucla sz_pooled; do go B3_$t bash code/probe.sh other B3 "$t"; done
for t in asd sz_cobre sz_ucla sz_pooled; do
 ok=1
 for s in 11 12 13; do bash code/b4extract.sh "$t" "$s" >>"logs/B4_$t.log" 2>&1 || ok=0; done
 if [[ $ok == 1 ]]; then go B4_$t bash code/probe.sh b4fit "$t"; else echo failed > "B4_$t.state"; fi
done
go B5 bash code/probe.sh other B5
