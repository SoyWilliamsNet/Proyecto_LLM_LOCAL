# Comprimir y descargar modelo entrenado
import shutil
from google.colab import files

print("📦 Comprimiendo modelo...")
shutil.make_archive("modelo_cisco_v2", "zip", ".", "modelo_cisco_v2")

print("💾 Descargando modelo (~350-400 MB)...")
files.download("modelo_cisco_v2.zip")

print("✅ Descarga iniciada")
print("\n📌 Guarda el ZIP en: D:\\LLM Local\\")
