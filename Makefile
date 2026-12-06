PY := .venv/bin/python

VERBOSE ?= false
JOBS ?= 8
EXPERIMENT ?= log_penalty
# Every job records its results as an MLflow run; training refuses to start
# when this tracking store is unreachable.
MLFLOW_TRACKING_URI ?= http://127.0.0.1:5000
# Probe run before a sweep; tests replace it with `true`.
MLFLOW_HEALTH = curl -fsS "$(MLFLOW_TRACKING_URI)/health" >/dev/null 2>&1
# One invocation writes a subtree per dataset; the layout is set by
# hydra.sweep.subdir in each experiments/conf/experiment/<name>.yaml.
SWEEP_DIR = rawdata/logs/multirun

.PHONY: help openloop sweep check-mlflow

help:
	@printf 'Usage: make <target> [VAR=value]\n'
	@printf 'Run scripts/init.sh first: it prepares the environment and starts MLflow.\n\n'
	@printf 'Targets:\n'
	@printf '  %-12s %s\n' 'sweep'    'train one experiment sweep and save run records'
	@printf '  %-12s %s\n' 'openloop' 'plot the currently configured VDP and pendulum datasets'
	@printf '\nVariables for sweep:\n'
	@printf '  %-12s %-44s %s\n' 'EXPERIMENT' 'experiments/conf/experiment/<name>.yaml' '(default: $(EXPERIMENT))'
	@printf '  %-12s %-44s %s\n' 'JOBS'       'parallel workers'            '(default: $(JOBS))'
	@printf '  %-12s %-44s %s\n' 'DEVICE'     'override the Hydra fit device, e.g. cuda:0' ''
	@printf '  %-12s %-44s %s\n' 'VERBOSE'    'stream progress to the console' '(default: $(VERBOSE))'
	@printf '\nAvailable experiments:\n'
	@ls experiments/conf/experiment/*.yaml | sed 's|.*/||; s|\.yaml$$||' | sort | sed 's/^/  /'
	@printf '\nRecords land in %s/<dataset>/<experiment>/<axis>/<job>/\n' '$(SWEEP_DIR)'
	@printf 'The <axis> level is set by hydra.sweep.subdir in each experiment file.\n'

openloop:
	$(PY) "studies/00_openloop/vdp/generate.py"
	$(PY) "studies/00_openloop/pendulum/generate.py"

check-mlflow:
	@$(MLFLOW_HEALTH) || { \
	  echo "MLflow is not reachable at $(MLFLOW_TRACKING_URI); run scripts/init.sh."; exit 2; }

sweep: check-mlflow
	@if find "$(SWEEP_DIR)" -path '*/$(EXPERIMENT)/*' \( -name 'run.jsonl' -o -name '*.json' \) -print -quit 2>/dev/null | grep -q .; then \
	  echo "$(SWEEP_DIR)/*/$(EXPERIMENT) already contains records; refusing to mix runs."; exit 2; \
	fi
	OMP_NUM_THREADS=1 MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) \
	  $(PY) scripts/train.py -m +experiment=$(EXPERIMENT) \
	  hydra/launcher=joblib hydra.launcher.n_jobs=$(JOBS) \
	  hydra.sweep.dir=$(SWEEP_DIR) \
	  env.verbose=$(VERBOSE) \
	  env.seed=42 $(if $(DEVICE),env.device=$(DEVICE))
