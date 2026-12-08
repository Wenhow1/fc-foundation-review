case " $* " in
 *' --arm pretrain-1L '*|*' --arm full-4L '*)
   dir="$here/../task7-j"
   while [[ ! -s "$dir/D0/train/done.json" && ! -s "$dir/D0/train/status.json" ]]; do sleep 30; done
   if [[ " $* " == *' --arm full-4L '* ]]; then
     while [[ ! -s "$here/train/design-region-v1/design-clean/stable/seed-11/tanh/pretrain-1L-b16-w0.1/progress.json" && ! -s "$here/train/design-region-v1/design-clean/stable/seed-11/tanh/pretrain-1L-b16-w0.1/status.json" ]]; do sleep 30; done
   fi
 ;;
esac
