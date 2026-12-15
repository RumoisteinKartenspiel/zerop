#!/bin/bash
# feed.sh URL TOTAL CHUNK TMPDIR: write URL to stdout via sequential 1-GB range requests with retries and 1-chunk prefetch
URL=$1; TOTAL=$2; CH=$3; T=$4; mkdir -p $T
get() { # i
  local s=$(( $1 * CH )); local e=$(( s + CH - 1 )); [ $e -ge $TOTAL ] && e=$((TOTAL-1)); local n=$((e-s+1))
  for try in 1 2 3 4 5 6 7 8 9 10; do
    curl -s --retry 5 --retry-delay 5 --speed-limit 2000000 --speed-time 60 -r $s-$e "$URL" -o $T/c$1.part
    if [ "$(stat -c %s $T/c$1.part 2>/dev/null)" = "$n" ]; then mv $T/c$1.part $T/c$1; return 0; fi
    echo "retry chunk $1 try $try" >&2; sleep 10
  done
  echo "FAILED chunk $1" >&2; return 1
}
N=$(( (TOTAL + CH - 1) / CH ))
get 0 || exit 1
for ((i=0;i<N;i++)); do
  if [ $((i+1)) -lt $N ]; then get $((i+1)) & P=$!; fi
  cat $T/c$i; rm -f $T/c$i
  echo "chunk $i/$N $(date +%T)" >&2
  if [ $((i+1)) -lt $N ]; then wait $P || exit 1; fi
done
