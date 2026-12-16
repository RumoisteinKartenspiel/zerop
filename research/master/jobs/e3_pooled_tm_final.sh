# TIMEOUT: 86400
# E3 second pass: wait (max 16 h) for E1 / E2 / E4b to finish, then re-collect the pooled TM-align truth.
W=/home/noahh/frontier_testbed/zerop_master; i=0; while [ $i -lt 1920 ] && ! { [ -s $W/e_review/e1/DONE ] && [ -s $W/e_review/e2/DONE ] && [ -s $W/e_review/e4/rerank_all.done ]; }; do sleep 30; i=$((i+1)); done
exec bash $W/jobs/e3_pooled_tm.sh
