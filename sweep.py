import wandb
from train import train, PROJECT

sweep_config = {
    "method": "bayes",
    "metric": {"name": "roc_auc", "goal": "maximize"},
    "parameters": {
        "model": {"value": "rf"},
        "n_estimators": {"values": [100, 200, 300, 500]},
        "max_depth": {"values": [None, 8, 12, 20]},
        "min_samples_leaf": {"values": [1, 2, 3, 5]},
    },
}

def run_sweep():
    train()

if __name__ == "__main__":
    sweep_id = wandb.sweep(sweep_config, project=PROJECT)
    wandb.agent(sweep_id, function=run_sweep, count=12)