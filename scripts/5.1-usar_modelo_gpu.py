import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import warnings
warnings.filterwarnings('ignore')

# ===== VERIFICAR GPU =====
if not torch.cuda.is_available():
    print("❌ ERROR: No se detectó GPU compatible con CUDA")
    print("💡 Usa 'usar_modelo_cpu.py' o 'usar_modelo_auto.py' en su lugar")
    exit(1)

GPU_NAME = torch.cuda.get_device_name(0)
GPU_MEMORY = torch.cuda.get_device_properties(0).total_memory / 1024**3

print("="*60)
print("🎮 MODO GPU ACTIVADO")
print("="*60)
print(f"GPU: {GPU_NAME}")
print(f"VRAM: {GPU_MEMORY:.1f} GB")
print(f"CUDA: {torch.version.cuda}")
print("="*60 + "\n")

print("🔧 Cargando modelo optimizado para GPU...\n")

# ===== CONFIGURACIÓN 4-BIT =====
print("📥 Cargando modelo base con cuantización 4-bit...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

base_model = AutoModelForCausalLM.from_pretrained(
    "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
    quantization_config=bnb_config,
    device_map="auto",  # Distribución automática en GPU
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B-Instruct-bnb-4bit")
tokenizer.pad_token = tokenizer.eos_token

# ===== CARGAR ADAPTADORES LORA =====
print("🎯 Cargando tu modelo Cisco entrenado...")
model = PeftModel.from_pretrained(base_model, "modelo_cisco_v2")
model.eval()

print("\n" + "="*60)
print("✅ ASISTENTE CISCO SWITCHING - LISTO")
print("="*60)
print(f"🎮 GPU: {GPU_NAME}")
print("⚡ Tiempo de respuesta: ~2-5 segundos")
print("Escribe 'salir' para terminar\n")

# ===== FUNCIÓN DE INFERENCIA =====
def preguntar(pregunta):
    prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>
{pregunta}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    print("🤔 Generando respuesta (~2-5 seg)...", end='', flush=True)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,  # Más tokens en GPU (más rápido)
            temperature=0.5,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id
        )
    
    respuesta = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Limpiar formato
    if "assistant<|end_header_id|>" in respuesta:
        respuesta = respuesta.split("assistant<|end_header_id|>")[-1].strip()
    
    respuesta = respuesta.replace("user\n", "").replace("assistant\n", "")
    
    print("\r" + " "*50 + "\r", end='')
    return respuesta.strip()

# ===== MODO INTERACTIVO =====
while True:
    pregunta = input("\n👤 Pregunta: ")
    
    if pregunta.lower() in ['salir', 'exit', 'quit', 'q']:
        # Limpiar memoria GPU
        torch.cuda.empty_cache()
        print("\n👋 ¡Hasta luego!")
        break
    
    if pregunta.strip():
        respuesta = preguntar(pregunta)
        print(f"🤖 {respuesta}\n")
        print("-"*60)
