# Copy to env.local.sh (ignored by git) and set the paths of your machine.
export TFC_DATA=/path/to/datasets
export TFC_OUT=/path/to/outputs
export TFC_WORK=/path/to/temporary/files
export TFC_SBATCH_FLAGS="--gpus=1 --cpus-per-task=8 --mem=32G"
export TFC_VENV_BASICTS=/path/to/venv/of/basicts
export TFC_VENV_CHRONOS=/path/to/venv/of/chronos
export HF_HOME=/path/to/huggingface/cache
export TFC_FLEXST_WEIGHTS=/path/to/FlexST_best.pth   # a .json file beside it holds the cost of the pre-training
