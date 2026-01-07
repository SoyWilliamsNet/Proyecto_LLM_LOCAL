# Cargar modelo v2 entrenado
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

print("✅ Modelo v2 cargado\n")

def preguntar(pregunta):
    prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>
{pregunta}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.5,        # Temperatura media
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.2, # Evitar repeticiones
            pad_token_id=tokenizer.eos_token_id
        )
    
    respuesta = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "assistant<|end_header_id|>" in respuesta:
        respuesta = respuesta.split("assistant<|end_header_id|>")[-1].strip()
    
    return respuesta

# Probar
print("="*60)
print("💬 PRUEBA DEL MODELO v2")
print("="*60)

preguntas_test = [
    "¿Cómo configurar VLAN en Cisco IOS?",
    "Diferencia entre trunk y access port",
    "¿Qué es VTP y cómo configurarlo?"
]

for i, pregunta in enumerate(preguntas_test, 1):
    print(f"\n{i}. P: {pregunta}")
    respuesta = preguntar(pregunta)
    print(f"   R: {respuesta}\n")
    print("-"*60)
