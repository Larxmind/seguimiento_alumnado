import subprocess
import time
import sys
import os

def ejecutar_comando(comando, descripcion, en_segundo_plano=False):
    print(f"\n[🔄] {descripcion}...")
    try:
        if en_segundo_plano:
            # Se ejecuta en paralelo sin bloquear esta terminal
            proceso = subprocess.Popen(comando, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return proceso
        else:
            # Espera a que termine para continuar el script
            resultado = subprocess.run(comando, shell=True, check=True)
            return resultado
    except subprocess.CalledProcessError as e:
        print(f"[❌] ERROR al ejecutar: {descripcion}. Detalles: {e}")
        sys.exit(1)

if __name__ == "__main__":
    print("======================================================================")
    print("🚀 SISTEMA DE ARRANQUE EN UN SOLO PASO - PFG INTELIGENCIA ARTIFICIAL")
    print("======================================================================")

    # 1. Levantar Kafka en Docker
    ejecutar_comando(
        "docker compose up -d", 
        "Levantando entorno local de Apache Kafka en Docker"
    )
    
    # Damos 5 segundos de margen para que el broker de Kafka esté totalmente operativo
    print("⏱️  Esperando 5 segundos a que Kafka inicialice los puertos...")
    time.sleep(5)

    # 2. Arrancar el Productor de Telemetría en segundo plano
    # Usamos el entorno virtual de Python para asegurar las librerías
    python_env = sys.executable
    script_productor = os.path.join("scripts", "productor_telemetria.py")
    
    proceso_productor = ejecutar_comando(
        f'"{python_env}" {script_productor}', 
        "Iniciando Productor de Streaming (Generador de Clics)", 
        en_segundo_plano=True
    )

    # Damos un pequeño margen para que pueble el topic con los primeros eventos
    time.sleep(2)

    # 3. Ejecutar el Pipeline del Jupyter Notebook de forma automatizada
    print("\n[🎯] Lanzando Pipeline Principal (ETL + Data Wrangling)...")
    # Convertimos tu notebook app.ipynb a un script temporal y lo ejecutamos, o usamos nbconvert
    # La forma más limpia sin instalar librerías extra es usar nbconvert (viene con Jupyter)
    comando_notebook = f'"{python_env}" -m jupyter nbconvert --to notebook --execute app.ipynb --output app_ejecutado.ipynb'
    
    ejecutar_comando(
        comando_notebook, 
        "Ejecutando celdas del Notebook 'app.ipynb' y guardando resultados"
    )

    print("\n======================================================================")
    print("✅ ¡TODO EL PROYECTO SE HA EJECUTADO CORRECTAMENTE!")
    print("======================================================================")
    print(" -> Kafka sigue corriendo en Docker.")
    print(" -> El productor sigue enviando datos en segundo plano.")
    print(" -> Tu dataset maestro consolidado está listo en 'datos_procesados/'.")
    print(" -> Puedes revisar el estado de la ejecución en 'app_ejecutado.ipynb'.")
    print("\n💡 Para apagar el entorno cuando termines, pulsa Ctrl+C o cierra esta ventana.")
    
    try:
        # Mantenemos el script vivo para que el productor siga enviando clics en segundo plano
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[🛑] Cerrando productor de telemetría...")
        proceso_productor.terminate()
        print("👋 ¡Hasta luego!")