from docx import Document
from pathlib import Path

carpeta_docs = Path(__file__).parent.parent / "documentos_manuales"
archivos = list(carpeta_docs.glob("*.docx"))

for archivo in archivos:
    print(f"\n{'='*60}")
    print(f"📄 ARCHIVO: {archivo.name}")
    print(f"{'='*60}\n")
    
    doc = Document(archivo)
    
    print(f"Total párrafos: {len(doc.paragraphs)}\n")
    print("PRIMEROS 20 PÁRRAFOS:\n")
    
    for i, parrafo in enumerate(doc.paragraphs[:20], 1):
        texto = parrafo.text.strip()
        if texto:
            print(f"[{i}] {texto[:100]}{'...' if len(texto) > 100 else ''}")
    
    print(f"\n... (mostrando solo primeros 20)")
