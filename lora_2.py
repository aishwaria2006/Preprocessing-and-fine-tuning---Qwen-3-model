import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer
)

# -------------------------
# 1. Load model in FP16 (NO quantization)
# -------------------------
model_id = "Qwen/Qwen2.5-0.5B"

tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

# -------------------------
# 2. Freeze ALL parameters
# -------------------------
for param in model.parameters():
    param.requires_grad = False

# -------------------------
# 3. Selective unfreezing
# -------------------------

# Unfreeze LM Head
for param in model.lm_head.parameters():
    param.requires_grad = True

# Unfreeze LAST transformer block
last_layer = model.model.layers[-1]
for param in last_layer.parameters():
    param.requires_grad = True

# -------------------------
# 4. Verify trainable parameters
# -------------------------
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())

print(f"Trainable parameters: {trainable}")
print(f"Total parameters: {total}")
print(f"Trainable %: {100 * trainable / total:.4f}%")

# -------------------------
# 5. Load Dataset
# -------------------------
dataset = load_dataset("json", data_files="train.json")

def format_prompt(example):
    text = (
        f"Instruction:\n{example['instruction']}\n\n"
        f"Input:\n{example['input']}\n\n"
        f"Answer:\n{example['output']}"
    )
    tokens = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=512
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_dataset = dataset["train"].map(format_prompt, remove_columns=dataset["train"].column_names)

# -------------------------
# 6. Training Arguments
# -------------------------
training_args = TrainingArguments(
    output_dir="./qwen_selective_ft",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=5e-5,   # IMPORTANT for real weights
    fp16=True,
    logging_steps=1,
    save_strategy="epoch",
    report_to="none"
)

# -------------------------
# 7. Trainer
# -------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

# -------------------------
# 8. Train
# -------------------------
trainer.train()

# -------------------------
# 9. Save model
# -------------------------
model.save_pretrained("qwen_selective_finetuned")
tokenizer.save_pretrained("qwen_selective_finetuned")

print("✅ Selective parameter fine-tuning completed successfully!")
