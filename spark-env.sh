module purge
module load Spark/3.5.1-foss-2023a-Java-17
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1

venvdir=$HOME/myvenv
if [ ! -e $venvdir ]; then
    python3 -m venv $venvdir
    source $venvdir/bin/activate
    pip3 install snapml torch-geometric optbinning sklearn2pmml lightgbm scikit-learn shap xgboost seaborn imblearn tensorboard torch-sparse 
else
    source $venvdir/bin/activate
fi
