import json
from pathlib import Path

print("Iniciando diagnóstico...\n")

# Ruta completa hardcodeada
json_path = Path(r"D:\LLM Local\dataset_generado\dataset_cisco_qa.json")

print(f"Buscando: {json_path}")
print(f"¿Existe? {json_path.exists()}")

if json_path.exists():
    print(f"Tamaño: {json_path.stat().st_size} bytes\n")
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"✅ JSON válido")
        print(f"Total elementos: {len(data)}")
        
        if len(data) > 0:
            print(f"\nPrimer elemento:")
            print(json.dumps(data[0], indent=2, ensure_ascii=False))
    
    except Exception as e:
        print(f"❌ Error leyendo JSON: {e}")
else:
    print("\n❌ Archivo NO encontrado")
    print("\nVerifica estos directorios:")
    
    carpeta = Path(r"D:\LLM Local\dataset_generado")
    if carpeta.exists():
        print(f"\nArchivos en {carpeta}:")
        for archivo in carpeta.iterdir():
            print(f"  - {archivo.name}")
    else:
        print(f"\n❌ Carpeta no existe: {carpeta}")
