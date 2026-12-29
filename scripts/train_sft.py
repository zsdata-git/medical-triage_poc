"""Reproduction de l’entraînement SFT du notebook 02_model_training_gpu(1).ipynb. POC expérimental, non clinique."""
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
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/sft")
    parser.add_argument("--output-dir", type=Path, required=True, help="Nouveau dossier pour ne pas écraser les résultats originaux")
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
    MAX_SEQ_LENGTH = 2048
    TRAINING_REPORTS_DIR = reports
    sft_train = pd.read_json(args.data_dir / "sft_train.jsonl", lines=True)
    sft_validation = pd.read_json(args.data_dir / "sft_validation.jsonl", lines=True)
    assert len(sft_train) == 3790 and len(sft_validation) == 474
    assert sft_train.id.is_unique and sft_validation.id.is_unique
    assert not set(sft_train.id) & set(sft_validation.id)
    from unsloth import FastLanguageModel
    import torch
    import random
    import numpy as np

    MODEL_ID = "Qwen/Qwen3-1.7B-Base"
    MAX_SEQ_LENGTH = 2048

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # Chargement du modèle et du tokenizer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=torch.float16,
        load_in_4bit=True,
        device_map={"": 0}
    )

    # Informations sur le modèle

    print("Modèle :", MODEL_ID)
    print("Architecture :", model.config.model_type)
    print("Nombre de couches :", model.config.num_hidden_layers)
    print("Dimension cachée :", model.config.hidden_size)
    print("Nombre de têtes d'attention :", model.config.num_attention_heads)
    print("Taille du vocabulaire :", len(tokenizer))
    print("Longueur maximale configurée :", MAX_SEQ_LENGTH)
    print("Quantification 4 bits :", getattr(model, "is_loaded_in_4bit", False))

    print(
        "Mémoire GPU allouée (Gio) :",
        round(torch.cuda.memory_allocated(0) / 1024**3, 2)
    )
    SYSTEM_PROMPT = """
    Tu es un assistant d'aide au triage médical.

    Analyse les informations cliniques disponibles et détermine
    le niveau d'urgence approprié parmi les trois classes suivantes :

    - maximale : évaluation médicale immédiate en urgence,
      notamment en présence d'un danger vital potentiel ou
      d'une situation nécessitant une intervention rapide.

    - moderee : évaluation médicale dans un délai adapté,
      sans signe identifié nécessitant une prise en charge
      immédiate en urgence.

    - differee : évaluation non urgente ou soins personnels
      adaptés, accompagnés de consignes de surveillance.

    Règles de sécurité :

    - Utilise uniquement les informations cliniques disponibles.
    - N'invente aucune information clinique manquante.
    - Ne considère pas une information absente comme un signe normal.
    - Identifie les signes d'alerte présents.
    - Ne présente pas une suspicion comme un diagnostic certain.
    - Ne prescris pas de traitement médicamenteux personnalisé.
    - Ne retarde jamais une prise en charge urgente pour poser
      des questions complémentaires.
    - Indique les signes nécessitant une réévaluation urgente
      lorsque la situation n'est pas immédiatement urgente.

    Retourne uniquement un objet JSON valide contenant
    exactement les cinq champs suivants :

    {
        "niveau_urgence": "",
        "justification": "",
        "signes_alerte": [],
        "questions_complementaires": [],
        "recommandation": ""
    }

    Contraintes :

    - niveau_urgence : maximale, moderee ou differee.
    - justification : texte non vide.
    - signes_alerte : liste de chaînes de caractères.
    - questions_complementaires : liste de chaînes de caractères.
    - recommandation : texte non vide.

    Les listes peuvent être vides si nécessaire.

    Réponds dans la langue de la situation clinique
    (français ou anglais), sans modifier les noms des champs
    JSON ni les valeurs autorisées du niveau d'urgence.

    N'ajoute aucun texte en dehors de l'objet JSON.
    """.strip()

    def format_prompt(instruction):
        return (
            f"{SYSTEM_PROMPT}\n\n"
            f"Patient : {instruction}\n\n"
            "Réponse :\n"
        )
    from datasets import Dataset

    def prepare_sft_dataset(df):

        records = []

        for row in df.to_dict("records"):

            messages = {
                message["role"]: message["content"]
                for message in row["messages"]
            }

            records.append({
                "prompt": format_prompt(messages["user"]),
                "completion": messages["assistant"] + tokenizer.eos_token
            })

        return Dataset.from_list(records)


    sft_train_dataset = prepare_sft_dataset(sft_train)
    sft_validation_dataset = prepare_sft_dataset(sft_validation)

    print("Train :", len(sft_train_dataset))
    print("Validation :", len(sft_validation_dataset))
    print("Colonnes :", sft_train_dataset.column_names)

    # Configuration des adaptateurs LoRA

    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05

    LORA_TARGET_MODULES = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ]

    FastLanguageModel.for_training(model)

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=LORA_TARGET_MODULES,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        use_rslora=False,
        loftq_config=None
    )

    model.print_trainable_parameters()

    from trl import SFTTrainer, SFTConfig

    SFT_OUTPUT_DIR = str(output / "checkpoints")

    sft_config = SFTConfig(
        output_dir=SFT_OUTPUT_DIR,

        # Apprentissage
        num_train_epochs=2,
        learning_rate=2e-4,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,

        # Optimisation
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,

        # Tokenisation et précision
        max_length=MAX_SEQ_LENGTH,
        completion_only_loss=True,
        packing=False,
        fp16=True,
        bf16=False,

        # Suivi expérimental
        logging_strategy="steps",
        logging_steps=10,

        eval_strategy="steps",
        eval_steps=50,

        save_strategy="steps",
        save_steps=50,
        save_total_limit=3,

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Reproductibilité
        seed=SEED,
        data_seed=SEED,

        report_to="none",
        run_name="M1_Qwen3_QLoRA_SFT"
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=sft_train_dataset,
        eval_dataset=sft_validation_dataset,
        args=sft_config
    )

    (reports / "sft_hyperparameters.json").write_text(sft_config.to_json_string(), encoding="utf-8")
    print("SFTTrainer initialisé.")

    # Vérification globale des données tokenisées

    for split, dataset in [
        ("train", trainer.train_dataset),
        ("validation", trainer.eval_dataset)
    ]:
        invalid_examples = 0

        for example in dataset:
            labels = np.asarray(example["labels"])
            input_ids = np.asarray(example["input_ids"])

            if (
                len(labels) != len(input_ids)
                or not np.any(labels == -100)
                or not np.any(labels != -100)
                or not np.array_equal(
                    labels[labels != -100],
                    input_ids[labels != -100]
                )
            ):
                invalid_examples += 1

        print(f"\n{split.upper()}")
        print("Nombre d'exemples :", len(dataset))
        print("Exemples invalides :", invalid_examples)

        assert invalid_examples == 0

    import torch

    initial_lora_state = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    initial_lora_parameters = sum(
        param.numel()
        for param in initial_lora_state.values()
    )

    print("Tenseurs sauvegardés :", len(initial_lora_state))
    print(f"Paramètres sauvegardés : {initial_lora_parameters:,}")

    assert initial_lora_parameters == 17_432_576

    print("État initial des adaptateurs LoRA sauvegardé en RAM.")

    from copy import deepcopy
    from trl import SFTTrainer
    from transformers import set_seed

    # Configuration spécifique au pilote
    pilot_args = deepcopy(trainer.args)

    pilot_args.max_steps = 10
    pilot_args.logging_steps = 1
    pilot_args.eval_strategy = "no"
    pilot_args.save_strategy = "no"
    pilot_args.load_best_model_at_end = False
    pilot_args.report_to = []
    pilot_args.output_dir = str(output / "pilot")

    set_seed(SEED)

    # Trainer indépendant pour le pilote
    pilot_trainer = SFTTrainer(
        model=model,
        args=pilot_args,
        train_dataset=trainer.train_dataset,
        processing_class=tokenizer,
        data_collator=trainer.data_collator
    )

    # Mesure des ressources GPU
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    # Entraînement pilote
    pilot_result = pilot_trainer.train()

    duration = time.perf_counter() - start_time

    print("\nDurée du pilote :", round(duration, 2), "secondes")

    print(
        "Mémoire GPU maximale allouée :",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "Go"
    )

    print("\nMétriques du pilote :")
    print(pilot_result.metrics)

    df_pilot_logs = pd.DataFrame(pilot_trainer.state.log_history)



    TRAINING_REPORTS_DIR = reports
    TRAINING_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df_pilot_logs.to_csv(
        TRAINING_REPORTS_DIR / "sft_pilot_logs.csv",
        index=False
    )

    pilot_metrics = {
        **pilot_result.metrics,
        "duration_seconds": duration,
        "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "optimization_steps": pilot_trainer.state.global_step
    }

    with open(
        TRAINING_REPORTS_DIR / "sft_pilot_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(pilot_metrics, f, indent=4)

    print("Résultats du pilote sauvegardés.")


    # Vérification que le pilote a modifié les poids
    modified_tensors = sum(
        not torch.equal(
            param.detach().cpu(),
            initial_lora_state[name]
        )
        for name, param in model.named_parameters()
        if name in initial_lora_state
    )

    print("Tenseurs modifiés pendant le pilote :", modified_tensors)

    assert modified_tensors > 0

    # Restauration des paramètres initiaux
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in initial_lora_state:
                param.copy_(initial_lora_state[name])

    # Vérification de la restauration
    restored = all(
        torch.equal(
            param.detach().cpu(),
            initial_lora_state[name]
        )
        for name, param in model.named_parameters()
        if name in initial_lora_state
    )

    assert restored

    model.zero_grad(set_to_none=True)

    # Libération des ressources du pilote
    del pilot_trainer

    gc.collect()
    torch.cuda.empty_cache()

    set_seed(SEED)

    print("Adaptateurs LoRA restaurés :", restored)
    print("Modèle prêt pour l'entraînement principal.")

    # Initialisation de l'entraînement principal

    set_seed(SEED)

    FastLanguageModel.for_training(model)

    # Vérification de l'état initial des adaptateurs
    assert all(
        torch.equal(
            param.detach().cpu(),
            initial_lora_state[name]
        )
        for name, param in model.named_parameters()
        if name in initial_lora_state
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=sft_train_dataset,
        eval_dataset=sft_validation_dataset,
        args=sft_config
    )

    # Vérification du protocole expérimental
    assert len(trainer.train_dataset) == 3790
    assert len(trainer.eval_dataset) == 474
    assert trainer.args.max_steps == -1
    assert trainer.args.num_train_epochs == 2

    print("Exemples train :", len(trainer.train_dataset))
    print("Exemples validation :", len(trainer.eval_dataset))
    print("Nombre d'epochs :", trainer.args.num_train_epochs)
    print("Learning rate :", trainer.args.learning_rate)
    print("Optimiseur initialisé :", trainer.optimizer is not None)

    print("\nTrainer principal prêt.")

    # Entraînement principal du modèle M1

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    sft_start_time = time.perf_counter()

    sft_result = trainer.train(
        resume_from_checkpoint=False
    )

    sft_duration = time.perf_counter() - sft_start_time

    sft_peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    print("\n========== RÉSULTATS SFT ==========\n")

    print("Durée en secondes :", round(sft_duration, 2))
    print("Durée en minutes :", round(sft_duration / 60, 2))
    print("Mémoire GPU maximale :", round(sft_peak_memory, 2), "Go")

    print("\nMétriques d'entraînement :")
    print(sft_result.metrics)

    print("\nMeilleur checkpoint :")
    print(trainer.state.best_model_checkpoint)

    print("\nMeilleure validation loss :")
    print(trainer.state.best_metric)

    print("\nNombre d'étapes :", trainer.state.global_step)

    import pandas as pd
    import matplotlib.pyplot as plt

    df_sft_logs = pd.DataFrame(trainer.state.log_history)

    df_sft_logs.to_csv(
        TRAINING_REPORTS_DIR / "sft_training_logs.csv",
        index=False
    )

    # Extraction des pertes
    train_losses = df_sft_logs.dropna(subset=["loss"])
    eval_losses = df_sft_logs.dropna(subset=["eval_loss"])

    # Courbes d'apprentissage
    plt.figure(figsize=(12, 6))

    plt.plot(
        train_losses["step"],
        train_losses["loss"],
        label="Training loss",
        marker="o",
        markersize=3
    )

    plt.plot(
        eval_losses["step"],
        eval_losses["eval_loss"],
        label="Validation loss",
        marker="s"
    )

    plt.axvline(
        trainer.state.global_step,
        linestyle="--",
        color="gray",
        label="Fin de l'entraînement"
    )

    plt.xlabel("Étapes d'optimisation")
    plt.ylabel("Loss")
    plt.title("Courbes d'apprentissage — M1 (SFT)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        TRAINING_REPORTS_DIR / "sft_learning_curves.png",
        dpi=150,
        bbox_inches="tight"
    )




    SFT_MODEL_DIR = output / "M1"

    SFT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Sauvegarde des adaptateurs LoRA et du tokenizer
    trainer.model.save_pretrained(str(SFT_MODEL_DIR))
    tokenizer.save_pretrained(str(SFT_MODEL_DIR))

    # Sauvegarde de l'état du trainer
    trainer.state.save_to_json(
        str(SFT_MODEL_DIR / "trainer_state.json")
    )

    # Sauvegarde des métriques d'entraînement
    sft_metrics = {
        **sft_result.metrics,
        "model_version": "M1",
        "training_method": "SFT-QLoRA",
        "duration_seconds": sft_duration,
        "peak_gpu_memory_gb": sft_peak_memory,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_loss": trainer.state.best_metric,
        "global_step": trainer.state.global_step
    }

    with open(
        TRAINING_REPORTS_DIR / "sft_training_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(sft_metrics, f, indent=4, ensure_ascii=False)

    # Vérification des fichiers essentiels
    assert (SFT_MODEL_DIR / "adapter_config.json").is_file()
    assert (SFT_MODEL_DIR / "adapter_model.safetensors").is_file()

    print("Fichiers sauvegardés :\n")

    for file in sorted(SFT_MODEL_DIR.iterdir()):
        if file.is_file():
            print(f"{file.name} : {file.stat().st_size / 1024**2:.2f} Mo")

    total_size = sum(
        file.stat().st_size
        for file in SFT_MODEL_DIR.rglob("*")
        if file.is_file()
    )

    print(f"\nTaille totale : {total_size / 1024**2:.2f} Mo")
    print("Adaptateurs M1 sauvegardés.")

if __name__ == "__main__":
    main()
