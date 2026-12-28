# source me: quiet_gate JOBFILE LANE NAME MAXLOAD MAXH: timed runs only on a machine with 1-min and 5-min load below MAXLOAD. While other jobs wait in the lane this job goes to the end of the queue
# (exit 0, requeued); otherwise it waits here, at most MAXH hours, then returns 1 (the caller must not record times).
quiet_gate() { local f=$1 lane=$2 nm=$3 mx=$4 mh=$5 i a b Q=/home/noahh/frontier_testbed/queue
  for i in $(seq 1 $((mh * 30))); do read -r a b _ < /proc/loadavg; [ "${a%.*}" -lt "$mx" ] && [ "${b%.*}" -lt "$mx" ] && return 0
    [ -n "$(ls $Q/$lane/pending 2>/dev/null)" ] && { echo "$(date -Is) load $a: requeued behind the other jobs"; sleep 60; $Q/qadd $lane $nm $f; exit 0; }; sleep 120; done; return 1; }
