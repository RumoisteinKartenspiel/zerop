F=$FOLDSEEK_BIN
nice -n 19 $F createdb ../../data/scop/pdbx fs/db/scope40 --threads 4 --gpu 0
nice -n 19 $F createdb fs/qpdb fs/db/qsub --threads 4 --gpu 0
