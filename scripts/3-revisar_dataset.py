import json
from pathlib import Path

def revisar_dataset():
    carpeta_raiz = Path(__file__).parent.parent
    dataset_path = carpeta_raiz / "dataset_generado" / "dataset_cisco_qa.json"
    
    print(f"🔍 Buscando dataset en: {dataset_path.absolute()}\n")
    
    if not dataset_path.exists():
        print(f"❌ Dataset no encontrado: {dataset_path.absolute()}")
        print(f"   Primero ejecuta: python scripts\\word_a_json.py")
        return
    
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    
    print(f"📊 ESTADÍSTICAS DEL DATASET")
    print(f"{'='*60}")
    print(f"Total pares Q&A: {len(dataset)}")
    
    # Análisis de calidad
    preguntas_cortas = sum(1 for d in dataset if len(d['instruction']) < 30)
    respuestas_cortas = sum(1 for d in dataset if len(d['response']) < 50)
    
    print(f"⚠️ Preguntas muy cortas (<30 chars): {preguntas_cortas}")
    print(f"⚠️ Respuestas muy cortas (<50 chars): {respuestas_cortas}")
    
    # Longitud promedio
    avg_q = sum(len(d['instruction']) for d in dataset) / len(dataset)
    avg_r = sum(len(d['response']) for d in dataset) / len(dataset)
    
    print(f"\n📏 Longitud promedio:")
    print(f"   Preguntas: {avg_q:.0f} caracteres")
    print(f"   Respuestas: {avg_r:.0f} caracteres")
    
    # Mostrar primeros 5 ejemplos
    print(f"\n📝 PRIMEROS 5 PARES:")
    print(f"{'='*60}")
    
    for i, par in enumerate(dataset[:5], 1):
        print(f"\n--- PAR #{i} ---")
        print(f"P: {par['instruction']}")
        print(f"R: {par['response'][:150]}{'...' if len(par['response']) > 150 else ''}")
    
    # Detectar duplicados
    preguntas_unicas = len(set(d['instruction'] for d in dataset))
    duplicados = len(dataset) - preguntas_unicas
    
    if duplicados > 0:
        print(f"\n⚠️ DUPLICADOS DETECTADOS: {duplicados} preguntas repetidas")
        print("   Para limpiarlos, edita el script y descomenta limpiar_duplicados()")
    
    print(f"\n{'='*60}")
    print(f"✅ Dataset guardado en: {dataset_path.absolute()}")

def limpiar_duplicados():
    """Elimina preguntas duplicadas del dataset"""
    carpeta_raiz = Path(__file__).parent.parent
    dataset_path = carpeta_raiz / "dataset_generado" / "dataset_cisco_qa.json"
    
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    
    # Eliminar duplicados manteniendo el primero
    vistos = set()
    dataset_limpio = []
    
    for par in dataset:
        if par['instruction'] not in vistos:
            vistos.add(par['instruction'])
            dataset_limpio.append(par)
    
    # Guardar
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(dataset_limpio, f, ensure_ascii=False, indent=2)
