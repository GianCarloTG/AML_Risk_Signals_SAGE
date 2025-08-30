#!/bin/bash

#SBATCH --partition=mcs.default.q
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=16384

#SBATCH --time=56:00:00

#SBATCH --output=/home/%u/spark/logs/%j.out

echo "=== I have $(nproc) CPUs available to me."

source $HOME/spark-env.sh

spark-submit \
  --master 'local[*]' \
  --driver-memory 16g \
  --executor-memory 8g \
  --conf spark.memory.fraction=0.6 \
  --conf spark.memory.storageFraction=0.2 \
  --conf spark.executor.memoryOverhead=2g \
  --conf spark.sql.parquet.enableVectorizedReader=false \
  --conf spark.task.maxFailures=4 \
  --conf spark.default.parallelism=32 \
  --conf spark.sql.shuffle.partitions=32 \
  thesis_spark/5_GNN_model.py

 
#spark-submit --master 'local[*]' thesis_spark/1_DataPreparation_IBM.py

#spark-submit --master 'local[*]' thesis_spark/2_1_FeatureCashBehave.py
#spark-submit --master 'local[*]' thesis_spark/2_2_FeatureRound.py
#spark-submit --master 'local[*]' thesis_spark/2_3_Feature_RFM.py
#spark-submit --master 'local[*]' thesis_spark/2_4FeatureBlackList.py
#spark-submit --master 'local[*]' thesis_spark/2_5FetureShell.py
#spark-submit --master 'local[*]' thesis_spark/2_6FeatureRapMovFounds.py
#spark-submit --master 'local[*]' thesis_spark/2_7FeatureGFP.py

#spark-submit --master 'local[*]' thesis_spark/3_1Encoding.py
#spark-submit --master 'local[*]' thesis_spark/3_2Merge.py

#spark-submit --master 'local[*]' thesis_spark/4_IBM_model.py
#spark-submit --master 'local[*]' thesis_spark/5_GNN_model.py


echo "=== I'm done!"
