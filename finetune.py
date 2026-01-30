import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model

# -------------------------
# 1. Model & Tokenizer
# -------------------------
model_id = "Qwen/Qwen2.5-0.5B"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

# -------------------------
# 2. LoRA Setup
# -------------------------
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# -------------------------
# 3. Load Dataset
# -------------------------
dataset = load_dataset("json", data_files="train.json")

def format_prompt(example):
    prompt = (
        f"Instruction:\n{example['instruction']}\n\n"
        f"Input:\n{example['input']}\n\n"
        f"Answer:\n{example['output']}"
    )
    tokens = tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=512
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_dataset = dataset["train"].map(format_prompt)

# -------------------------
# 4. Training Arguments
# -------------------------
training_args = TrainingArguments(
    output_dir="./qwen_lora_output",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=5,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=1,
    save_strategy="epoch",
    report_to="none"
)

# -------------------------
# 5. Trainer
# -------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

# -------------------------
# 6. Train
# -------------------------
trainer.train()

# -------------------------
# 7. Save LoRA Adapters
# -------------------------
model.save_pretrained("qwen_lora_adapters")
tokenizer.save_pretrained("qwen_lora_adapters")

print("✅ Fine-tuning complete!")
