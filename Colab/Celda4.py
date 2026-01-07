# RE-ENTRENAMIENTO OPTIMIZADO (fix completo)
from unsloth import FastLanguageModel
import torch
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments
import json

# Cargar dataset
with open('dataset_cisco_qa.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"📚 Dataset: {len(data)} pares\n")

dataset = Dataset.from_list(data)

# Formato (mismo que antes, está correcto)
def format_prompts(examples):
    texts = []
    for instruction, response in zip(examples['instruction'], examples['response']):
        text = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>
{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
{response}<|eot_id|>"""
        texts.append(text)
    return {"text": texts}

dataset = dataset.map(format_prompts, batched=True)

# Cargar modelo LIMPIO (importante: empezar de cero)
print("📥 Cargando modelo base LIMPIO...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = True,
)

# LoRA configuración
print("🔧 Configurando LoRA...")
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

# ENTRENAMIENTO CON PARÁMETROS MEJORADOS
print("⚙️ Configurando entrenamiento OPTIMIZADO...")
print("   - 12 epochs (antes: 5) ⬆️")
print("   - Learning rate 8e-4 (antes: 3e-4) ⬆️")
print("   - Logging cada 3 steps para monitoreo\n")

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 2048,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 30,              # MÁS warmup (antes: 10)
        num_train_epochs = 12,          # MÁS epochs (antes: 5) ⭐
        learning_rate = 8e-4,           # Learning rate MÁS ALTO (antes: 3e-4) ⭐
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 3,              # Log más frecuente (antes: 10)
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "cosine",
        seed = 3407,
        output_dir = "outputs",
        report_to = "none",             # Desactivar wandb
    ),
)

print("🚀 INICIANDO RE-ENTRENAMIENTO (12-15 minutos)...")
print("="*60)

trainer.train()

print("\n" + "="*60)
print("✅ RE-ENTRENAMIENTO COMPLETO")
print("="*60)

# Verificar loss final
log_history = trainer.state.log_history
losses = [log['loss'] for log in log_history if 'loss' in log]

print(f"\n📊 ANÁLISIS DEL ENTRENAMIENTO:")
print(f"   Loss inicial: {losses[0]:.4f}")
print(f"   Loss final:   {losses[-1]:.4f}")
print(f"   Reducción:    {((losses[0]-losses[-1])/losses[0]*100):.1f}%")

if losses[-1] < 0.3:
    print("\n✅✅✅ EXCELENTE - Modelo bien entrenado")
elif losses[-1] < 0.8:
    print("\n✅ ACEPTABLE - Debería funcionar")
else:
    print("\n⚠️ AÚN ALTO - Puede necesitar más epochs")

# Guardar modelo v2
print("\n💾 Guardando modelo...")
model.save_pretrained("modelo_cisco_v2")
tokenizer.save_pretrained("modelo_cisco_v2")
print("✅ Guardado como: modelo_cisco_v2")
