import json
import re
from pathlib import Path
from docx import Document

def extraer_pares_de_word(ruta_word):
    """Extrae pares P/R de un archivo Word"""
    doc = Document(ruta_word)
    texto_completo = "\n".join([p.text for p in doc.paragraphs])
    
    # Dividir por líneas
    lineas = [l.strip() for l in texto_completo.split('\n') if l.strip()]
    
    pares = []
    i = 0
    
    while i < len(lineas):
        linea = lineas[i]
        
        # Buscar pregunta
        if linea.startswith('P:') or linea.startswith('Pregunta:'):
            pregunta = linea.replace('P:', '').replace('Pregunta:', '').strip()
            
            # Buscar respuesta siguiente
            if i + 1 < len(lineas):
                siguiente = lineas[i + 1]
                
                if siguiente.startswith('R:') or siguiente.startswith('Respuesta:'):
                    respuesta = siguiente.replace('R:', '').replace('Respuesta:', '').strip()
                    
                    pares.append({
                        "instruction": pregunta,
                        "response": respuesta
                    })
                    
                    i += 2  # Saltar pregunta y respuesta
                    continue
        
        i += 1
    
    return pares

def extraer_pares_de_txt(ruta_txt):
    """Extrae pares P/R de un archivo .txt"""
    with open(ruta_txt, 'r', encoding='utf-8') as f:
        contenido = f.read()
    
    lineas = [l.strip() for l in contenido.split('\n') if l.strip()]
    
    pares = []
    i = 0
    
    while i < len(lineas):
        linea = lineas[i]
        
        if linea.startswith('P:') or linea.startswith('Pregunta:'):
            pregunta = linea.replace('P:', '').replace('Pregunta:', '').strip()
            
            if i + 1 < len(lineas):
                siguiente = lineas[i + 1]
                
                if siguiente.startswith('R:') or siguiente.startswith('Respuesta:'):
                    respuesta = siguiente.replace('R:', '').replace('Respuesta:', '').strip()
                    
                    pares.append({
                        "instruction": pregunta,
                        "response": respuesta
                    })
                    
                    i += 2
                    continue
        
        i += 1
    
    return pares

def main():
    carpeta_raiz = Path(__file__).parent.parent
    carpeta_docs = carpeta_raiz / "documentos_manuales"
    
    # Crear carpeta si no existe
    carpeta_docs.mkdir(exist_ok=True)
    
    print(f"🔍 Buscando archivos en: {carpeta_docs.absolute()}\n")
    
    # Buscar archivos Word y txt
    archivos_word = list(carpeta_docs.glob("*.docx"))
    archivos_txt = list(carpeta_docs.glob("*.txt"))
    
    if not archivos_word and not archivos_txt:
        print(f"❌ No se encontraron archivos .docx o .txt en:")
        print(f"   {carpeta_docs.absolute()}")
        print(f"\nColoca tus archivos ahí y vuelve a ejecutar.")
        return
    
    print(f"✅ Encontrados:")
    print(f"   - {len(archivos_word)} archivos Word (.docx)")
    print(f"   - {len(archivos_txt)} archivos texto (.txt)")
    print()
    
    dataset_completo = []
    
    # Procesar Word
    for word_path in archivos_word:
        print(f"📄 Procesando: {word_path.name}")
        pares = extraer_pares_de_word(word_path)
        dataset_completo.extend(pares)
        print(f"   ✅ {len(pares)} pares extraídos\n")
    
    # Procesar txt
    for txt_path in archivos_txt:
        print(f"📄 Procesando: {txt_path.name}")
        pares = extraer_pares_de_txt(txt_path)
        dataset_completo.extend(pares)
        print(f"   ✅ {len(pares)} pares extraídos\n")
    
    # Eliminar duplicados
    preguntas_vistas = set()
    dataset_unico = []
    
    for par in dataset_completo:
        if par['instruction'] not in preguntas_vistas:
            preguntas_vistas.add(par['instruction'])
            dataset_unico.append(par)
    
    duplicados = len(dataset_completo) - len(dataset_unico)
    
    # Guardar
    output_path = carpeta_raiz / "dataset_generado" / "dataset_cisco_qa.json"
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset_unico, f, ensure_ascii=False, indent=2)
    
    print(f"{'='*60}")
    print(f"🎉 CONVERSIÓN COMPLETA!")
    print(f"📊 Total pares extraídos: {len(dataset_completo)}")
    if duplicados > 0:
        print(f"🧹 Duplicados eliminados: {duplicados}")
    print(f"📦 Pares únicos finales: {len(dataset_unico)}")
    print(f"💾 Guardado en: {output_path.absolute()}")
    print(f"{'='*60}")
    
    # Mostrar primeros 3 ejemplos
    if dataset_unico:
        print(f"\n📝 PRIMEROS 3 PARES:")
        for i, par in enumerate(dataset_unico[:3], 1):
            print(f"\n--- PAR #{i} ---")
            print(f"P: {par['instruction']}")
            print(f"R: {par['response'][:150]}{'...' if len(par['response']) > 150 else ''}")

if __name__ == "__main__":
    main()
