# MODO INTERACTIVO - Versión final
from unsloth import FastLanguageModel
import torch

print("🔧 Cargando modelo_cisco_v2...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "./modelo_cisco_v2",
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = True,
)

FastLanguageModel.for_inference(model)

print("✅ Modelo cargado\n")
print("="*60)
print("💬 ASISTENTE CISCO SWITCHING")
print("="*60)
print("Escribe 'salir' para terminar\n")

def preguntar(pregunta):
    prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>
{pregunta}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.5,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id
        )
    
    respuesta = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Limpiar formato (MEJORADO)
    if "assistant<|end_header_id|>" in respuesta:
        respuesta = respuesta.split("assistant<|end_header_id|>")[-1].strip()
    
    # Quitar texto residual
    respuesta = respuesta.replace("user\n", "").replace("assistant\n", "")
    respuesta = respuesta.strip()
    
    return respuesta

# LOOP INTERACTIVO
while True:
    pregunta = input("\n👤 Pregunta: ")
    
    if pregunta.lower() in ['salir', 'exit', 'quit', 'q']:
        print("\n👋 ¡Hasta luego!")
        break
    
    if pregunta.strip():
        print("🤔 Generando...", end='', flush=True)
        respuesta = preguntar(pregunta)
        print(f"\r🤖 {respuesta}\n")
        print("-"*60)
