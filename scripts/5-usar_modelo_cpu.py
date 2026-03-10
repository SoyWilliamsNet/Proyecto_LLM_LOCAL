import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import warnings
warnings.filterwarnings('ignore')

print("🔧 Cargando modelo en CPU (tarda 2-3 min la primera vez)...\n")

# Cargar modelo base
print("📥 Cargando modelo base...")
base_model = AutoModelForCausalLM.from_pretrained(
    "unsloth/Llama-3.2-1B-Instruct",  # Versión sin cuantización
    torch_dtype=torch.float32,  # CPU necesita float32
    device_map="cpu",
    low_cpu_mem_usage=True,
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B-Instruct")
tokenizer.pad_token = tokenizer.eos_token

# Cargar adaptadores LoRA (tu modelo entrenado)
print("🎯 Cargando tu modelo Cisco entrenado...")
model = PeftModel.from_pretrained(base_model, "modelo_cisco_v2")
model.eval()

# Optimización CPU
torch.set_num_threads(4)  # Usa 4 cores de tu i5

print("\n" + "="*60)
print("✅ ASISTENTE CISCO SWITCHING - LISTO")
print("="*60)
print("⏱️  Cada respuesta tarda ~30-60 segundos en CPU")
print("Escribe 'salir' para terminar\n")

def preguntar(pregunta):
    prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>
{pregunta}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    
    inputs = tokenizer(prompt, return_tensors="pt")
    
    print("🤔 Generando respuesta (30-60 seg)...", end='', flush=True)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,  # Limitado para velocidad
            temperature=0.5,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.2,
            num_beams=1,  # Sin beam search (más rápido)
            pad_token_id=tokenizer.eos_token_id
        )
    
    respuesta = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Limpiar formato
    if "assistant<|end_header_id|>" in respuesta:
        respuesta = respuesta.split("assistant<|end_header_id|>")[-1].strip()
    elif pregunta in respuesta:
        # Corta la pregunta del output y toma solo la respuesta
        respuesta = respuesta.replace(pregunta, "").strip()
    
    respuesta = respuesta.replace("user\n", "").replace("assistant\n", "").strip()
    
    print("\r" + " "*50 + "\r", end='')  # Borrar mensaje
    return respuesta.strip()

# MODO INTERACTIVO
while True:
    pregunta = input("\n👤 Pregunta: ")
    
    if pregunta.lower() in ['salir', 'exit', 'quit', 'q']:
        print("\n👋 ¡Hasta luego!")
        break
    
    if pregunta.strip():
        respuesta = preguntar(pregunta)
        print(f"🤖 {respuesta}\n")
        print("-"*60)
