# Verificar que subió bien
import json

with open('dataset_cisco_qa.json', 'r', encoding='utf-8') as f:
    dataset = json.load(f)

print(f"✅ Dataset cargado: {len(dataset)} pares")
print(f"\nPrimer ejemplo:")
print(f"P: {dataset[0]['instruction']}")
print(f"R: {dataset[0]['response'][:100]}...")
