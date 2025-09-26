import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit
from scipy.fft import fft, fftfreq
import os

# Crear carpeta graphs si no existe
if not os.path.exists('graphs'):
    os.makedirs('graphs')
    print("Carpeta 'graphs' creada")

def cargar_datos(filename):
    data = pd.read_csv(filename, sep='\t', skiprows=3)

    data.columns = ['Tiempo', 'Posicion', 'Velocidad', 'Aceleracion',
                       'Angulo', 'Velocidad_Angular', 'Aceleracion_Angular']

    data = data.dropna()

    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors='coerce')

    data = data.dropna()

    print(f"✓ Datos cargados exitosamente")
    print(f"  - Número de puntos: {len(data)}")
    print(f"  - Tiempo total: {data['Tiempo'].max() - data['Tiempo'].min():.2f} segundos")
    print(f"  - Rango de tiempo: {data['Tiempo'].min():.2f} a {data['Tiempo'].max():.2f} s")

    return data

filename1 = "biela-manivela-20Hz-15-09-2025.txt"
filename2 = "biela-manivela-10Hz-15-09-2025.txt"
filename3 = "biela-manivela-30Hz-15-09-2025.txt"

data20Hz = cargar_datos(filename1)
data10Hz = cargar_datos(filename2)
data30Hz = cargar_datos(filename3)

def analizar_movimiento_angular(data, titulo=""):


    t = data['Tiempo'].values
    angulo = data['Angulo'].values
    vel_angular = data['Velocidad_Angular'].values
    acel_angular = data['Aceleracion_Angular'].values

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))

    ax1.plot(t, angulo, 'b-', linewidth=2)
    ax1.set_ylabel('Ángulo (rad)')
    ax1.set_title(f'Ángulo de la Manivela vs Tiempo {titulo}')
    ax1.grid(True, alpha=0.3)

    ax2.plot(t, vel_angular, 'r-', linewidth=2)
    ax2.set_ylabel('Velocidad Angular (rad/s)')
    ax2.set_title(f'Velocidad Angular vs Tiempo {titulo}')

    vel_promedio = np.mean(vel_angular)
    ax2.axhline(y=vel_promedio, color='k', linestyle='--',
               label=f'Promedio: {vel_promedio:.2f} rad/s')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    ax3.plot(t, acel_angular, 'g-', linewidth=2)
    ax3.set_ylabel('Aceleración Angular (rad/s²)')
    ax3.set_xlabel('Tiempo (s)')
    ax3.set_title(f'Aceleración Angular vs Tiempo {titulo}')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    # Guardar gráfico
    filename_save = f"graphs/movimiento_angular{titulo.replace('(', '_').replace(')', '').replace(' ', '_')}.png"
    plt.savefig(filename_save, dpi=300, bbox_inches='tight')
    print(f"Gráfico guardado: {filename_save}")

    plt.show()

    vel_desviacion = np.std(vel_angular)
    coef_variacion = (vel_desviacion / abs(vel_promedio)) * 100
    print(f"Velocidad angular promedio: {vel_promedio:.3f} rad/s")
    print(f"Desviación estándar: {vel_desviacion:.3f} rad/s")
    print(f"Coeficiente de variación: {coef_variacion:.1f}%")

    return vel_promedio

def analizar_movimiento_lineal(data, titulo=""):
    t = data['Tiempo'].values
    posicion = data['Posicion'].values
    velocidad = data['Velocidad'].values
    aceleracion = data['Aceleracion'].values

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))

    ax1.plot(t, posicion, 'b-', linewidth=2)
    ax1.set_ylabel('Posición (m)')
    ax1.set_title(f'Posición del Pistón vs Tiempo {titulo}')
    ax1.grid(True, alpha=0.3)

    ax2.plot(t, velocidad, 'r-', linewidth=2)
    ax2.set_ylabel('Velocidad (m/s)')
    ax2.set_title(f'Velocidad del Pistón vs Tiempo {titulo}')
    ax2.grid(True, alpha=0.3)

    ax3.plot(t, aceleracion, 'g-', linewidth=2)
    ax3.set_ylabel('Aceleración (m/s²)')
    ax3.set_xlabel('Tiempo (s)')
    ax3.set_title(f'Aceleración del Pistón vs Tiempo {titulo}')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    # Guardar gráfico
    filename_save = f"graphs/movimiento_lineal{titulo.replace('(', '_').replace(')', '').replace(' ', '_')}.png"
    plt.savefig(filename_save, dpi=300, bbox_inches='tight')
    print(f"Gráfico guardado: {filename_save}")

    plt.show()
    print(f"Posición - Rango: {posicion.min():.4f} a {posicion.max():.4f} m")
    print(f"Velocidad - Rango: {velocidad.min():.4f} a {velocidad.max():.4f} m/s")
    print(f"Aceleración - Rango: {aceleracion.min():.4f} a {aceleracion.max():.4f} m/s²")

valor_promedio_10Hz = analizar_movimiento_angular(data10Hz, "(10Hz)")
valor_promedio_20Hz = analizar_movimiento_angular(data20Hz, "(20Hz)")
valor_promedio_30Hz = analizar_movimiento_angular(data30Hz, "(30Hz)")
print(valor_promedio_10Hz)
print(valor_promedio_10Hz)
print(valor_promedio_10Hz)
analizar_movimiento_lineal(data10Hz, "(10Hz)")
analizar_movimiento_lineal(data20Hz, "(20Hz)")
analizar_movimiento_lineal(data30Hz, "(30Hz)")
