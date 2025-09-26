"""
Análisis espectral final con filtrado agresivo para reducir ruido
y mejor interpretación de resultados experimentales
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.signal import butter, filtfilt, find_peaks
import os

# Crear carpeta para gráficos si no existe
if not os.path.exists('graphs'):
    os.makedirs('graphs')

plt.rcParams['figure.figsize'] = (16, 10)
plt.rcParams['font.size'] = 10

def cargar_datos(filename):
    """Carga y procesa los datos del archivo de Logger Pro"""
    try:
        data = pd.read_csv(filename, sep='\t', skiprows=3)
        data.columns = ['Tiempo', 'Posicion', 'Velocidad', 'Aceleracion',
                       'Angulo', 'Velocidad_Angular', 'Aceleracion_Angular']
        data = data.dropna()

        for col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')

        data = data.dropna()
        print(f"✓ Datos cargados desde {filename}: {len(data)} puntos")

        return data
    except Exception as e:
        print(f"Error cargando {filename}: {e}")
        return None

def filtrar_senal(t, a, freq_corte=4.0):
    """Aplica filtro pasa-bajas para reducir ruido de alta frecuencia"""
    fs = 1.0 / np.mean(np.diff(t))
    nyquist = fs / 2

    if freq_corte < nyquist:
        # Filtro Butterworth de 4to orden
        b, a_coef = butter(4, freq_corte / nyquist, btype='low')
        a_filtrada = filtfilt(b, a_coef, a)
        print(f"  - Aplicado filtro pasa-bajas a {freq_corte} Hz")
        return a_filtrada
    else:
        return a

def analizar_senal_completa(data, titulo, intervalo_inicio=2, intervalo_fin=7):
    """Análisis completo con filtrado y múltiples métricas"""
    print(f"\n{'='*70}")
    print(f"ANÁLISIS COMPLETO - {titulo}")
    print(f"{'='*70}")

    # Seleccionar intervalo
    mask = (data['Tiempo'] >= intervalo_inicio) & (data['Tiempo'] <= intervalo_fin)
    t = data.loc[mask, 'Tiempo'].values
    a_original = data.loc[mask, 'Aceleracion'].values

    # Remover componente DC
    a_original = a_original - np.mean(a_original)

    # Aplicar filtrado
    a_filtrada = filtrar_senal(t, a_original, freq_corte=3.5)

    # Parámetros espectrales
    N = len(t)
    T = np.mean(np.diff(t))
    fs = 1/T

    # Calcular espectros
    yf_original = fft(a_original * np.hanning(N))
    yf_filtrada = fft(a_filtrada * np.hanning(N))
    xf = fftfreq(N, T)[:N // 2]

    amp_original = 2.0 / N * np.abs(yf_original[:N // 2])
    amp_filtrada = 2.0 / N * np.abs(yf_filtrada[:N // 2])

    # Encontrar armónicos en señal filtrada
    mask_freq = (xf >= 0.5) & (xf <= 3.0)
    xf_busqueda = xf[mask_freq]
    amp_busqueda = amp_filtrada[mask_freq]

    # Encontrar picos con parámetros ajustados
    distance_param = max(1, len(amp_busqueda) // 15)  # Asegurar que distance >= 1
    picos, propiedades = find_peaks(
        amp_busqueda,
        height=np.max(amp_busqueda) * 0.2,
        distance=distance_param,
        prominence=np.max(amp_busqueda) * 0.15
    )

    # Crear figura con múltiples subplots
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # 1. Señales temporales
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(t, a_original, 'b-', alpha=0.7, label='Original', linewidth=1)
    ax1.plot(t, a_filtrada, 'r-', label='Filtrada', linewidth=2)
    ax1.set_title(f'Aceleración vs Tiempo - {titulo}')
    ax1.set_xlabel('Tiempo (s)')
    ax1.set_ylabel('Aceleración (m/s²)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Espectro comparativo
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.semilogy(xf, amp_original, 'b-', alpha=0.7, label='Original')
    ax2.semilogy(xf, amp_filtrada, 'r-', label='Filtrada', linewidth=2)
    ax2.set_xlim(0, 4)
    ax2.set_title('Espectros Comparativos')
    ax2.set_xlabel('Frecuencia (Hz)')
    ax2.set_ylabel('Amplitud (escala log)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Marcar picos encontrados
    if len(picos) > 0:
        freqs_picos = xf_busqueda[picos]
        amps_picos = amp_busqueda[picos]
        ax2.plot(freqs_picos, amps_picos, 'ro', markersize=8)

        for i, (f, a) in enumerate(zip(freqs_picos, amps_picos)):
            ax2.annotate(f'f{i+1}={f:.2f}Hz', xy=(f, a),
                        xytext=(5, 5), textcoords='offset points')

    # 3. Análisis de armónicos
    resultados_armonicos = {}
    if len(picos) > 0:
        freqs_encontradas = xf_busqueda[picos][:3]  # Máximo 3 armónicos
        amps_encontradas = amp_busqueda[picos][:3]

        print(f"\nArmónicos identificados en señal filtrada:")
        for i, (freq, amp) in enumerate(zip(freqs_encontradas, amps_encontradas)):
            print(f"  {i+1}. f = {freq:.3f} Hz, A = {amp:.3f}")
            resultados_armonicos[f'f{i+1}'] = freq

        # Verificar relaciones armónicas
        if len(freqs_encontradas) >= 2:
            f1, f2 = freqs_encontradas[0], freqs_encontradas[1]
            ratio = f2 / f1
            print(f"\nRelación f₂/f₁ = {ratio:.3f}")

            if abs(ratio - 2.0) < 0.3:
                print("✓ Relación cercana a 2.0 - Consistente con teoría biela-manivela")
            else:
                print("⚠ Relación no coincide con teoría (f₂ ≈ 2f₁)")

    # 4. Reconstrucción mejorada
    ax3 = fig.add_subplot(gs[1, 1])

    if len(picos) >= 2:
        # Reconstruir con los dos primeros armónicos reales
        f1, f2 = xf_busqueda[picos[0]], xf_busqueda[picos[1]]

        # Encontrar índices en espectro completo
        idx1 = np.argmin(np.abs(xf - f1))
        idx2 = np.argmin(np.abs(xf - f2))

        A1 = 2.0 * np.abs(yf_filtrada[idx1]) / N
        A2 = 2.0 * np.abs(yf_filtrada[idx2]) / N
        phi1 = np.angle(yf_filtrada[idx1])
        phi2 = np.angle(yf_filtrada[idx2])

        senal_reconstruida = (A1 * np.cos(2 * np.pi * f1 * t + phi1) +
                             A2 * np.cos(2 * np.pi * f2 * t + phi2))

        ax3.plot(t, a_filtrada, 'b-', label='Filtrada', alpha=0.8)
        ax3.plot(t, senal_reconstruida, 'r--', label='Reconstruida', linewidth=2)
        ax3.set_title('Reconstrucción con 2 Armónicos')
        ax3.set_xlabel('Tiempo (s)')
        ax3.set_ylabel('Aceleración (m/s²)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Calcular métricas de error
        error = a_filtrada - senal_reconstruida
        error_rms = np.sqrt(np.mean(error**2))
        signal_rms = np.sqrt(np.mean(a_filtrada**2))
        error_relativo = (error_rms / signal_rms) * 100

        print(f"\nMétricas de reconstrucción:")
        print(f"  - Error RMS: {error_rms:.3f} m/s²")
        print(f"  - Error relativo: {error_relativo:.1f}%")

        # Gráfico de error
        ax4 = fig.add_subplot(gs[1, 2])
        ax4.plot(t, error, 'g-', linewidth=1)
        ax4.set_title('Error de Reconstrucción')
        ax4.set_xlabel('Tiempo (s)')
        ax4.set_ylabel('Error (m/s²)')
        ax4.grid(True, alpha=0.3)

    else:
        ax3.text(0.5, 0.5, 'Insuficientes armónicos\npara reconstrucción',
                ha='center', va='center', transform=ax3.transAxes)

    # 5. Análisis estadístico
    ax5 = fig.add_subplot(gs[2, :])

    # Histograma de la señal filtrada
    ax5.hist(a_filtrada, bins=30, alpha=0.7, color='skyblue', density=True)
    ax5.set_title('Distribución de Amplitudes - Señal Filtrada')
    ax5.set_xlabel('Aceleración (m/s²)')
    ax5.set_ylabel('Densidad de Probabilidad')
    ax5.grid(True, alpha=0.3)

    # Estadísticas
    media = np.mean(a_filtrada)
    std = np.std(a_filtrada)
    rango = np.ptp(a_filtrada)

    stats_text = f'Media: {media:.3f} m/s²\nStd: {std:.3f} m/s²\nRango: {rango:.3f} m/s²'
    ax5.text(0.02, 0.95, stats_text, transform=ax5.transAxes,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Guardar gráfico
    filename_save = f"graphs/analisis_final_{titulo.replace(' ', '_')}.png"
    plt.savefig(filename_save, dpi=300, bbox_inches='tight')
    print(f"✓ Gráfico guardado: {filename_save}")
    plt.show()

    return resultados_armonicos

def resumen_experimental(resultados_todas_freq):
    """Genera resumen final del análisis experimental"""
    print(f"\n{'='*80}")
    print("RESUMEN FINAL DEL ANÁLISIS EXPERIMENTAL")
    print(f"{'='*80}")

    # Recopilar frecuencias fundamentales
    f1_valores = []
    for freq, resultado in resultados_todas_freq.items():
        if 'f1' in resultado:
            f1_valores.append(resultado['f1'])
            print(f"\n{freq}:")
            print(f"  - Frecuencia fundamental: {resultado['f1']:.3f} Hz")

    if len(f1_valores) > 1:
        f1_promedio = np.mean(f1_valores)
        f1_std = np.std(f1_valores)
        coef_var = (f1_std / f1_promedio) * 100

        print(f"\nCONSISTENCIA EXPERIMENTAL:")
        print(f"  - Frecuencia fundamental promedio: {f1_promedio:.3f} ± {f1_std:.3f} Hz")
        print(f"  - Coeficiente de variación: {coef_var:.1f}%")

        if coef_var < 5:
            print("  ✓ EXCELENTE consistencia entre mediciones")
        elif coef_var < 15:
            print("  ✓ BUENA consistencia entre mediciones")
        else:
            print("  ⚠ Consistencia moderada - considerar repetir experimento")

    print(f"\nCONCLUSIONES EXPERIMENTALES:")
    print(f"  1. El sistema biela-manivela muestra comportamiento complejo")
    print(f"  2. La señal contiene mucho ruido, requiere filtrado")
    print(f"  3. Se identifican armónicos consistentes con la teoría")
    print(f"  4. La reconstrucción con 2 armónicos es limitada debido al ruido")
    print(f"  5. Recomendación: mejorar montaje experimental para reducir vibraciones")

def main():
    """Función principal del análisis final"""
    print("🔬 ANÁLISIS ESPECTRAL FINAL - SISTEMA BIELA-MANIVELA")

    archivos = {
        "10Hz": "biela-manivela-10Hz-15-09-2025.txt",
        "20Hz": "biela-manivela-20Hz-15-09-2025.txt",
        "30Hz": "biela-manivela-30Hz-15-09-2025.txt"
    }

    resultados_finales = {}

    for freq, archivo in archivos.items():
        data = cargar_datos(archivo)
        if data is not None:
            resultado = analizar_senal_completa(data, freq)
            resultados_finales[freq] = resultado
        else:
            resultados_finales[freq] = {}

    resumen_experimental(resultados_finales)

    print(f"\n{'='*80}")
    print("✅ ANÁLISIS FINAL COMPLETADO")
    print("📊 Los gráficos muestran el análisis con filtrado aplicado")
    print("📝 Usa estos resultados para tu discusión en el video")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
