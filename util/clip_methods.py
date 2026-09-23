"""The current CLIP benchmark roster: Full-FT + four families × G/P/U.

Role labels describe the benchmark grouping, not an assertion that every
method was originally a federated domain-generalization algorithm. Every
method is evaluated on all G/P/U metrics. PEGO is the published spelling of
the method sometimes called FEGO in the experiment plan.
"""

# algorithm, model, display name, fine-tuning family, benchmark role
CLIP_METHODS = [
    ('fedavg', 'biomedclip', 'FedAvg + Full-FT', 'Baselines', 'Global'),
    ('fedavglora', 'biomedclip_lora', 'FedLoRA', 'LoRA', 'Global'),
    ('fedsalora', 'biomedclip_lora', 'FedSA-LoRA', 'LoRA', 'P'),
    ('fedpego', 'biomedclip_pego', 'FedAvg + PEGO-CLIP†', 'LoRA', 'U'),
    ('promptfl', 'biomedclip_prompt', 'PromptFL', 'Prompt', 'Global'),
    ('fedpgp', 'biomedclip_fedpgp', 'FedPGP', 'Prompt', 'P'),
    ('tripclip', 'biomedclip_trip', 'TRIP-CLIP', 'Prompt', 'U'),
    ('fedclip', 'biomedclip_fedclip', 'FedCLIP', 'Adapter', 'Global'),
    ('fedmedclip', 'biomedclip_fedmedclip', 'FedMedCLIP', 'Adapter', 'P'),
    ('clipadapter', 'biomedclip_adapter', 'FedAvg + CLIP-Adapter†', 'Adapter', 'U'),
    ('lastkblocks', 'biomedclip_lastkblocks', 'Selective Layer FT', 'Selective', 'Global'),
    ('fedselect', 'biomedclip_fedselect', 'FedSelect', 'Selective', 'P'),
    ('clipast', 'biomedclip_ast', 'FedAvg + CLIP-AST†', 'Selective', 'U'),
]
CLIP_MODELS = {row[0]: row[1] for row in CLIP_METHODS}
