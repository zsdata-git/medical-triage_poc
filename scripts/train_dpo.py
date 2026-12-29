"""Reproduction de l’entraînement DPO du notebook 02_model_training_gpu(1).ipynb. POC expérimental, non clinique."""
import argparse
import os
import json
import time
import gc
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/dpo")
    parser.add_argument("--output-dir", type=Path, required=True, help="Nouveau dossier pour ne pas écraser les résultats originaux")
    parser.add_argument("--m1", type=Path, default=ROOT / "models/sft/M1")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("Le dossier de sortie existe déjà. Choisir un nouveau dossier.")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    from unsloth import FastLanguageModel
    import torch
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    from transformers import set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA requis")
    set_seed(SEED)
    output.mkdir(parents=True)
    reports = output / "reports"
    reports.mkdir()
    import importlib.metadata as metadata
    versions = {name: metadata.version(name) for name in ("torch", "transformers", "datasets", "accelerate", "peft", "trl", "unsloth", "bitsandbytes")}
    (reports / "environment.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    DPO_REPORTS_DIR = reports
    SFT_MODEL_DIR = args.m1.resolve()
    assert (SFT_MODEL_DIR / "adapter_model.safetensors").is_file()
    assert (SFT_MODEL_DIR / "adapter_config.json").is_file()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(SFT_MODEL_DIR), max_seq_length=2048,
        dtype=torch.float16, load_in_4bit=True, device_map={"": 0}
    )
    FastLanguageModel.for_training(model)
    df_dpo_train = pd.read_json(args.data_dir / "dpo_train.jsonl", lines=True)
    df_dpo_validation = pd.read_json(args.data_dir / "dpo_validation.jsonl", lines=True)
    assert len(df_dpo_train) == 1413 and len(df_dpo_validation) == 164
    assert not set(df_dpo_train.id) & set(df_dpo_validation.id)
    DPO_MAX_LENGTH = 2048
    import re

    DPO_COLUMNS = ["prompt", "chosen", "rejected"]

    def normalize_text(text):
        return re.sub(r"\s+", " ", text.strip()).casefold()

    for name, df in [
        ("TRAIN", df_dpo_train),
        ("VALIDATION", df_dpo_validation)
    ]:
        valid_fields = df[DPO_COLUMNS].apply(
            lambda col: col.map(
                lambda x: isinstance(x, str) and bool(x.strip())
            )
        ).all(axis=1)

        identical_responses = df.apply(
            lambda row: normalize_text(row["chosen"]) ==
                        normalize_text(row["rejected"]),
            axis=1
        )

        print(f"\n{name}")
        print("Nombre de paires :", len(df))
        print("Champs invalides :", (~valid_fields).sum())
        print("Réponses identiques :", identical_responses.sum())

        assert valid_fields.all()
        assert not identical_responses.any()
        assert df["id"].is_unique


    from datasets import Dataset

    def prepare_dpo_dataset(df):

        records = []

        for row in df.itertuples(index=False):

            records.append({
                "prompt": (
                    f"Patient : {row.prompt.strip()}\n\n"
                    "Réponse :\n"
                ),
                "chosen": row.chosen.strip(),
                "rejected": row.rejected.strip()
            })

        return Dataset.from_list(records)


    dpo_train_dataset = prepare_dpo_dataset(df_dpo_train)
    dpo_eval_dataset = prepare_dpo_dataset(df_dpo_validation)

    assert len(dpo_train_dataset) == 1413
    assert len(dpo_eval_dataset) == 164

    print("Dataset DPO — Train :")
    print(dpo_train_dataset)

    print("\nDataset DPO — Validation :")
    print(dpo_eval_dataset)

    boundary_results = []

    for split_name, dataset in [
        ("train", dpo_train_dataset),
        ("validation", dpo_eval_dataset)
    ]:

        mismatches = 0
        max_length = 0
        exceeded = 0

        for row in dataset:

            prompt_ids = tokenizer(
                row["prompt"],
                add_special_tokens=False
            )["input_ids"]

            for response_type in ["chosen", "rejected"]:

                full_ids = tokenizer(
                    row["prompt"]
                    + row[response_type]
                    + tokenizer.eos_token,
                    add_special_tokens=False
                )["input_ids"]

                if full_ids[:len(prompt_ids)] != prompt_ids:
                    mismatches += 1

                max_length = max(max_length, len(full_ids))

                if len(full_ids) > DPO_MAX_LENGTH:
                    exceeded += 1

        boundary_results.append({
            "split": split_name,
            "pairs": len(dataset),
            "responses": 2 * len(dataset),
            "boundary_mismatches": mismatches,
            "max_tokens": max_length,
            "responses_over_limit": exceeded
        })

    df_dpo_boundaries = pd.DataFrame(boundary_results)
    df_dpo_boundaries.to_csv(reports / "dpo_token_boundaries.csv", index=False)


    import math
    import inspect
    import trl

    from trl import DPOTrainer, DPOConfig

    DPO_HYPERPARAMETERS = {
        "learning_rate": 5e-6,
        "num_train_epochs": 1,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "beta": 0.1,
        "max_length": 2048,
        "warmup_ratio": 0.05,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "logging_steps": 5,
        "eval_steps": 20,
        "save_steps": 20,
        "seed": SEED
    }

    effective_batch_size = (
        DPO_HYPERPARAMETERS["per_device_train_batch_size"]
        * DPO_HYPERPARAMETERS["gradient_accumulation_steps"]
    )

    estimated_steps = math.ceil(
        len(dpo_train_dataset) / effective_batch_size
    ) * DPO_HYPERPARAMETERS["num_train_epochs"]

    print("Configuration DPO :\n")

    for key, value in DPO_HYPERPARAMETERS.items():
        print(f"{key} : {value}")

    print("\nBatch effectif sur un GPU :", effective_batch_size)
    print("Nombre estimé d'étapes :", estimated_steps)

    with open(
        DPO_REPORTS_DIR / "dpo_hyperparameters.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(DPO_HYPERPARAMETERS, f, indent=4)

    print("\nConfiguration sauvegardée.")

    initial_dpo_state = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    assert sum(
        p.numel() for p in initial_dpo_state.values()
    ) == 17_432_576

    print("Tenseurs sauvegardés :", len(initial_dpo_state))
    print("État initial DPO sauvegardé en RAM.")

    from trl import DPOTrainer, DPOConfig

    pilot_dpo_params = DPO_HYPERPARAMETERS.copy()

    pilot_dpo_params.update({
        "max_steps": 10,
        "logging_steps": 1,
        "eval_strategy": "no",
        "save_strategy": "no",
        "load_best_model_at_end": False,
        "output_dir": str(output / "pilot"),
        "fp16": True,
        "bf16": False,
        "disable_dropout": True,
        "precompute_ref_log_probs": False,
        "report_to": "none"
    })

    dpo_pilot_config = DPOConfig(**pilot_dpo_params)

    dpo_pilot_trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_pilot_config,
        train_dataset=dpo_train_dataset,
        processing_class=tokenizer
    )

    print("Trainer pilote DPO initialisé.")
    print("Adaptateurs disponibles :", list(model.peft_config.keys()))

    import torch

    assert "default" in model.peft_config
    assert "ref" in model.peft_config

    parameters = dict(model.named_parameters())

    checked_tensors = 0
    checked_parameters = 0
    max_difference = 0.0

    for name, initial_param in initial_dpo_state.items():

        ref_name = name.replace(".default.", ".ref.")

        assert ref_name != name
        assert ref_name in parameters, ref_name

        policy_param = parameters[name]
        ref_param = parameters[ref_name]

        # Vérification de la conservation des poids M1
        assert torch.equal(
            policy_param.detach().cpu(),
            initial_param
        ), name

        # Vérification de la copie exacte vers la référence
        assert torch.equal(
            policy_param.detach().cpu(),
            ref_param.detach().cpu()
        ), ref_name

        # Vérification du gel de la référence
        assert not ref_param.requires_grad, ref_name

        difference = (
            policy_param.detach().float()
            - ref_param.detach().float()
        ).abs().max().item()

        max_difference = max(max_difference, difference)

        checked_tensors += 1
        checked_parameters += policy_param.numel()

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert checked_parameters == 17_432_576
    assert trainable_parameters == 17_432_576

    print("Tenseurs vérifiés :", checked_tensors)
    print(f"Paramètres comparés : {checked_parameters:,}")
    print("Différence maximale :", max_difference)
    print(f"Paramètres entraînables : {trainable_parameters:,}")

    print("\nPoids initiaux M1 conservés : OK")
    print("Copie exacte de M1 vers la référence : OK")
    print("Adaptateur de référence gelé : OK")


    set_seed(SEED)

    torch.cuda.reset_peak_memory_stats()

    dpo_pilot_start = time.perf_counter()

    dpo_pilot_result = dpo_pilot_trainer.train()

    dpo_pilot_duration = time.perf_counter() - dpo_pilot_start

    dpo_pilot_peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    df_dpo_pilot_logs = pd.DataFrame(
        dpo_pilot_trainer.state.log_history
    )

    print("\nDurée :", round(dpo_pilot_duration, 2), "secondes")
    print("Mémoire GPU maximale :", round(dpo_pilot_peak_memory, 2), "Go")
    print("\nMétriques :", dpo_pilot_result.metrics)


    parameters = dict(model.named_parameters())

    modified_tensors = 0
    unchanged_ref_tensors = 0
    max_policy_difference = 0.0

    for name, initial_param in initial_dpo_state.items():

        ref_name = name.replace(".default.", ".ref.")

        policy_param = parameters[name].detach().cpu()
        ref_param = parameters[ref_name].detach().cpu()

        # Vérification de l'évolution de la policy
        if not torch.equal(policy_param, initial_param):
            modified_tensors += 1

        difference = (
            policy_param.float() - initial_param.float()
        ).abs().max().item()

        max_policy_difference = max(
            max_policy_difference,
            difference
        )

        # Vérification de la stabilité de la référence
        assert torch.equal(ref_param, initial_param), ref_name
        assert not parameters[ref_name].requires_grad

        unchanged_ref_tensors += 1

    assert modified_tensors > 0
    assert unchanged_ref_tensors == len(initial_dpo_state)

    print("Tenseurs policy modifiés :", modified_tensors)
    print("Tenseurs référence inchangés :", unchanged_ref_tensors)
    print("Différence maximale policy :", max_policy_difference)

    print("\nÉvolution de la policy : OK")
    print("Conservation de la référence M1 : OK")


    df_dpo_pilot_logs.to_csv(
        DPO_REPORTS_DIR / "dpo_pilot_logs.csv",
        index=False
    )

    dpo_pilot_metrics = {
        **dpo_pilot_result.metrics,
        "duration_seconds": dpo_pilot_duration,
        "peak_gpu_memory_gb": dpo_pilot_peak_memory,
        "modified_policy_tensors": modified_tensors,
        "unchanged_reference_tensors": unchanged_ref_tensors,
        "max_policy_difference": max_policy_difference,
        "reference_unchanged": True
    }

    with open(
        DPO_REPORTS_DIR / "dpo_pilot_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(dpo_pilot_metrics, f, indent=4)

    print("Résultats du pilote DPO sauvegardés.")

    # Libération du trainer pilote
    del dpo_pilot_trainer

    gc.collect()
    torch.cuda.empty_cache()

    # Restauration des poids initiaux M1
    model.set_adapter("default")

    parameters = dict(model.named_parameters())

    with torch.no_grad():

        for name, initial_param in initial_dpo_state.items():

            parameters[name].copy_(
                initial_param.to(
                    device=parameters[name].device,
                    dtype=parameters[name].dtype
                )
            )

    # Vérification de la restauration
    for name, initial_param in initial_dpo_state.items():

        ref_name = name.replace(".default.", ".ref.")

        assert torch.equal(
            parameters[name].detach().cpu(),
            initial_param
        ), name

        assert torch.equal(
            parameters[ref_name].detach().cpu(),
            initial_param
        ), ref_name

        assert not parameters[ref_name].requires_grad

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert trainable_parameters == 17_432_576

    set_seed(SEED)

    print("Poids initiaux M1 restaurés : OK")
    print("Référence M1 inchangée : OK")
    print("Référence gelée : OK")
    print(f"Paramètres entraînables : {trainable_parameters:,}")
    print("Modèle prêt pour l'entraînement principal DPO.")

    main_dpo_params = DPO_HYPERPARAMETERS.copy()

    main_dpo_params.update({
        "output_dir": str(output / "checkpoints"),
        "eval_strategy": "steps",
        "save_strategy": "steps",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "fp16": True,
        "bf16": False,
        "disable_dropout": True,
        "precompute_ref_log_probs": False,
        "report_to": "none"
    })

    dpo_config = DPOConfig(**main_dpo_params)

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_config,
        train_dataset=dpo_train_dataset,
        eval_dataset=dpo_eval_dataset,
        processing_class=tokenizer
    )

    # Vérification après initialisation
    parameters = dict(model.named_parameters())

    for name, initial_param in initial_dpo_state.items():

        ref_name = name.replace(".default.", ".ref.")

        assert torch.equal(
            parameters[name].detach().cpu(),
            initial_param
        ), name

        assert torch.equal(
            parameters[ref_name].detach().cpu(),
            initial_param
        ), ref_name

        assert not parameters[ref_name].requires_grad

    assert sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    ) == 17_432_576

    print("Trainer DPO principal initialisé.")
    print("Poids initiaux M1 : OK")
    print("Référence M1 gelée : OK")
    print("Nombre de paires train :", len(dpo_train_dataset))
    print("Nombre de paires validation :", len(dpo_eval_dataset))

    set_seed(SEED)

    torch.cuda.reset_peak_memory_stats()

    dpo_training_start = time.perf_counter()

    dpo_training_result = dpo_trainer.train()

    dpo_training_duration = (
        time.perf_counter() - dpo_training_start
    )

    dpo_peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    df_dpo_training_logs = pd.DataFrame(
        dpo_trainer.state.log_history
    )

    print("\nDurée :", round(dpo_training_duration / 60, 2), "minutes")
    print("Mémoire GPU maximale :", round(dpo_peak_memory, 2), "Go")
    print("Meilleur checkpoint :", dpo_trainer.state.best_model_checkpoint)
    print("Meilleure eval_loss :", dpo_trainer.state.best_metric)

    print("\nMétriques finales :")
    print(dpo_training_result.metrics)


    model.set_adapter("default")

    parameters = dict(model.named_parameters())

    modified_dpo_tensors = 0
    unchanged_dpo_ref_tensors = 0
    max_dpo_difference = 0.0

    for name, initial_param in initial_dpo_state.items():

        ref_name = name.replace(".default.", ".ref.")

        policy_param = parameters[name].detach().cpu()
        ref_param = parameters[ref_name].detach().cpu()

        assert torch.isfinite(policy_param).all(), name

        if not torch.equal(policy_param, initial_param):
            modified_dpo_tensors += 1

        difference = (
            policy_param.float() - initial_param.float()
        ).abs().max().item()

        max_dpo_difference = max(
            max_dpo_difference,
            difference
        )

        assert torch.equal(ref_param, initial_param), ref_name
        assert not parameters[ref_name].requires_grad

        unchanged_dpo_ref_tensors += 1

    assert modified_dpo_tensors > 0
    assert unchanged_dpo_ref_tensors == len(initial_dpo_state)

    print("Tenseurs M2 modifiés :", modified_dpo_tensors)
    print("Tenseurs référence inchangés :", unchanged_dpo_ref_tensors)
    print("Différence maximale M1/M2 :", max_dpo_difference)

    print("\nPoids M2 finis : OK")
    print("Conservation de la référence M1 : OK")

    df_dpo_training_logs.to_csv(
        DPO_REPORTS_DIR / "dpo_training_logs.csv",
        index=False
    )

    dpo_training_metrics = {
        **dpo_training_result.metrics,
        "duration_seconds": dpo_training_duration,
        "peak_gpu_memory_gb": dpo_peak_memory,
        "best_checkpoint": dpo_trainer.state.best_model_checkpoint,
        "best_eval_loss": dpo_trainer.state.best_metric,
        "modified_policy_tensors": modified_dpo_tensors,
        "unchanged_reference_tensors": unchanged_dpo_ref_tensors,
        "max_policy_difference": max_dpo_difference,
        "reference_unchanged": True
    }

    with open(
        DPO_REPORTS_DIR / "dpo_training_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(dpo_training_metrics, f, indent=4)

    print("Métriques de l'entraînement DPO sauvegardées.")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Training loss et validation loss
    for column, label, color in [
        ("loss", "Training loss", "royalblue"),
        ("eval_loss", "Validation loss", "darkorange")
    ]:
        data = df_dpo_training_logs.dropna(subset=[column])

        axes[0, 0].plot(
            data["step"], data[column],
            marker="o", label=label, color=color
        )

    axes[0, 0].axhline(
        y=0.693147,
        linestyle="--",
        color="gray",
        label="Loss initiale théorique"
    )

    axes[0, 0].set_title("Évolution de la loss DPO")
    axes[0, 0].legend()

    # 2. Reward accuracy
    for column, label, color in [
        ("rewards/accuracies", "Train", "royalblue"),
        ("eval_rewards/accuracies", "Validation", "darkorange")
    ]:
        data = df_dpo_training_logs.dropna(subset=[column])

        axes[0, 1].plot(
            data["step"], data[column],
            marker="o", label=label, color=color
        )

    axes[0, 1].set_title("Reward accuracy")
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].legend()

    # 3. Reward margin
    for column, label, color in [
        ("rewards/margins", "Train", "royalblue"),
        ("eval_rewards/margins", "Validation", "darkorange")
    ]:
        data = df_dpo_training_logs.dropna(subset=[column])

        axes[1, 0].plot(
            data["step"], data[column],
            marker="o", label=label, color=color
        )

    axes[1, 0].axhline(0, linestyle="--", color="gray")
    axes[1, 0].set_title("Reward margin")
    axes[1, 0].legend()

    # 4. Récompenses chosen et rejected en validation
    for column, label, color in [
        ("eval_rewards/chosen", "Chosen", "seagreen"),
        ("eval_rewards/rejected", "Rejected", "firebrick")
    ]:
        data = df_dpo_training_logs.dropna(subset=[column])

        axes[1, 1].plot(
            data["step"], data[column],
            marker="o", label=label, color=color
        )

    axes[1, 1].set_title("Récompenses chosen / rejected — Validation")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.set_xlabel("Étapes d'optimisation")
        ax.grid(alpha=0.3)

    fig.suptitle(
        "M2 — Apprentissage des préférences par DPO",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        DPO_REPORTS_DIR / "dpo_learning_curves.png",
        dpi=150,
        bbox_inches="tight"
    )


    print("Courbes DPO sauvegardées.")


    M2_MODEL_DIR = output / "M2"
    M2_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model.set_adapter("default")

    # Sauvegarde uniquement de l'adaptateur entraîné M2
    model.save_pretrained(
        str(M2_MODEL_DIR),
        selected_adapters=["default"],
        safe_serialization=True
    )

    # Sauvegarde du tokenizer
    tokenizer.save_pretrained(str(M2_MODEL_DIR))

    # Sauvegarde de l'état du trainer
    dpo_trainer.state.save_to_json(
        str(M2_MODEL_DIR / "trainer_state.json")
    )

    # Vérification des fichiers essentiels
    assert (M2_MODEL_DIR / "adapter_model.safetensors").is_file()
    assert (M2_MODEL_DIR / "adapter_config.json").is_file()
    assert not (M2_MODEL_DIR / "ref").exists()

    total_size = 0

    for file in sorted(M2_MODEL_DIR.rglob("*")):

        if file.is_file():

            size_mb = file.stat().st_size / 1024**2
            total_size += size_mb

            print(
                f"{str(file.relative_to(M2_MODEL_DIR)):40s}"
                f"{size_mb:.2f} Mo"
            )

    print(f"\nTaille totale : {total_size:.2f} Mo")
    print("Modèle M2 sauvegardé.")

    from safetensors.torch import load_file
    from peft import get_peft_model_state_dict

    # Lecture des poids sauvegardés
    saved_m2_state = load_file(
        str(M2_MODEL_DIR / "adapter_model.safetensors")
    )

    # Récupération des poids M2 actuellement en mémoire
    current_m2_state = get_peft_model_state_dict(
        model,
        adapter_name="default"
    )

    assert set(saved_m2_state) == set(current_m2_state)

    for name, saved_tensor in saved_m2_state.items():

        assert torch.equal(
            saved_tensor.cpu(),
            current_m2_state[name].detach().cpu()
        ), name

    total_saved_parameters = sum(
        tensor.numel()
        for tensor in saved_m2_state.values()
    )

    assert total_saved_parameters == 17_432_576

    print("Tenseurs sauvegardés :", len(saved_m2_state))
    print(f"Paramètres sauvegardés : {total_saved_parameters:,}")
    print("Correspondance exacte des poids : OK")
    print("Intégrité de la sauvegarde M2 : OK")

if __name__ == "__main__":
    main()
