# Verificar que se guardó
import os

if os.path.exists('modelo_cisco_v2'):
    print("✅ modelo_cisco_v2 existe")
    archivos = os.listdir('modelo_cisco_v2')
    print(f"   Archivos: {len(archivos)} encontrados")
    print(f"   Tamaño aprox: {sum(os.path.getsize(f'modelo_cisco_v2/{f}') for f in archivos) / (1024*1024):.1f} MB")
else:
    print("❌ Modelo NO encontrado")
