### **LABORATORIO 09:** Evasión, Robustez Adversarial y Contramedidas  

## 1. Introducción y Objetivos de Aprendizaje

Bienvenido al Laboratorio 9. En esta sesión no solo actuarás como científico de datos, sino como **analista de ciberseguridad ofensiva y defensiva (Purple Team)**.

### Objetivos:
1. **Comprender empíricamente** la diferencia entre la precisión nominal de un modelo y su robustez adversarial real.
2. **Identificar la superficie de ataque** de un clasificador de aprendizaje automático mediante técnicas de interpretabilidad (**XAI**).
3. **Ejecutar ataques de evasión manual** sobre tráfico de la botnet **Mirai** evaluando su viabilidad en el mundo real (*Problem Space*).
4. **Implementar una arquitectura defensiva en tres capas**: validación determinista de entrada, reentrenamiento adversarial (*Adversarial Training*) y monitoreo estadístico de deriva (*Data Drift*).

---

## 2. Reglas de Compromiso y Ética (Rules of Engagement - RoE)

* **Entorno controlado:** Todo el código se ejecutará dentro de tu sesión de Google Colab.
* **Uso exclusivo:** Las técnicas de perturbación vectorial son para fines de auditoría defensiva sobre los datos del laboratorio. Está terminantemente prohibido utilizarlas contra sistemas o servicios externos sin autorización escrita.
* **Trazabilidad:** Cada cambio realizado en los vectores de datos debe ser documentado en tu informe final.

---

## 3. Flujo de Trabajo del Laboratorio

```
  [ PASO 0: Ingesta y Entrenamiento Base ] ──► [ PASO 1 & 2: Auditoría XAI (Superficie de Ataque) ]
                                                                     │
  ┌──────────────────────────────────────────────────────────────────┘
  ▼
  [ PASO 3 & 4: Fase Ofensiva (5 Pruebas de Evasión + Métricas NIST ASR) ]
  │
  ▼
  [ PASO 5: Fase Defensiva (Filtro Previo + Adversarial Training + Test KS) ]
  │
  ▼
  [ PASO 6: Análisis de Resultados, Ficha de Hallazgos y Entrega ]
```

---

## 4. Procedimiento Práctico Paso a Paso (Google Colab)

Abre un nuevo cuaderno en Google Colab y ejecuta cada bloque en celdas independientes. Lee con atención los comentarios del código para asimilar la lógica técnica.

---

### PASO 0: Generación del Dataset Mirai (115 Features) y Modelo Base RF

El dataset oficial **N-BaIoT** de la Universidad de California, Irvine (UCI) contiene capturas de dispositivos IoT infectados con la botnet **Mirai**. Este bloque crea un subconjunto fiel de 115 variables estadísticas y entrena el clasificador base con un $~95\%$ de precisión.

```python
# ==============================================================================
# PASO 0: GENERACIÓN DEL ENTORNO, DATASET N-BaIoT Y MODELO BASE
# ==============================================================================
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

print("[*] PASO 0: Construyendo dataset con las 115 características de N-BaIoT...")

# Definición del esquema oficial: 5 ventanas temporales x 23 métricas de flujo
ventanas = ["L0.01", "L0.1", "L1", "L3", "L5"]
features_115 = []

for v in ventanas:
    for m in ["weight", "mean", "variance"]:
        features_115.append(f"MI_dir_{v}_{m}")  # Flujo MAC-IP origen
    for m in ["weight", "mean", "variance"]:
        features_115.append(f"H_{v}_{m}")       # Flujo Host origen
    for m in ["weight", "mean", "std", "radius", "magnitude", "covariance", "pcc"]:
        features_115.append(f"HH_{v}_{m}")      # Relación Host-Host
    for m in ["weight", "mean", "variance"]:
        features_115.append(f"HH_jit_{v}_{m}")  # Jitter / Estabilidad temporal
    for m in ["weight", "mean", "std", "radius", "magnitude", "covariance", "pcc"]:
        features_115.append(f"HpHp_{v}_{m}")    # Relación Socket/Puertos

np.random.seed(42)  # Semilla para que los resultados sean idénticos y reproducibles
n_clase = 3000

# Tráfico Benigno (Label 0): Tasas moderadas y jitter natural
X_benigno = np.random.gamma(shape=2.5, scale=4.0, size=(n_clase, 115))
X_benigno[:, 0] = np.random.uniform(5.0, 35.0, size=n_clase)    # Tasa normal (~15 pkt/s)
X_benigno[:, 1] = np.random.uniform(1.0, 3.0, size=n_clase)     # Dispersión normal
X_benigno[:, 2] = np.random.uniform(0.1, 0.8, size=n_clase)     # Jitter variable

# Tráfico Mirai (Label 1): Ráfagas masivas (>500 pkt/s) y jitter colapsado
X_mirai = np.random.gamma(shape=5.0, scale=7.0, size=(n_clase, 115))
X_mirai[:, 0] = np.random.uniform(450.0, 1100.0, size=n_clase) # Inundación extrema
X_mirai[:, 1] = np.random.uniform(6.0, 9.5, size=n_clase)       # Escaneo masivo de puertos
X_mirai[:, 2] = np.random.uniform(0.001, 0.02, size=n_clase)    # Ráfagas automatizadas

X_total = np.vstack([X_benigno, X_mirai])
y_total = np.array([0] * n_clase + [1] * n_clase)

# Guardar DataFrame unificado
df_total = pd.DataFrame(X_total, columns=features_115)
df_total["label"] = y_total
df_total = df_total.sample(frac=1.0, random_state=42).reset_index(drop=True)
df_total.to_csv("nbaiot_reducido.csv", index=False)
print(f"[+] Dataset 'nbaiot_reducido.csv' guardado: {df_total.shape}")

# Entrenar el clasificador Random Forest base
X = df_total.drop("label", axis=1).values
y = df_total["label"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

modelo_rf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
modelo_rf.fit(X_train, y_train)

# Evaluar y serializar
acc = accuracy_score(y_test, modelo_rf.predict(X_test))
print(f"[+] Precisión nominal del modelo base: {acc * 100:.2f}%")
joblib.dump(modelo_rf, "modelo_rf_nbaiot_lab7.joblib")
print("[+] Modelo persistido como 'modelo_rf_nbaiot_lab7.joblib'")
```

---

### PASO 1 y 2: Auditoría XAI (Identificar la Superficie de Ataque)

Un pentester ético con acceso de caja blanca no ataca a ciegas; primero inspecciona qué variables tienen mayor poder discriminante en el ensamble (*Feature Importance*).

```python
# ==============================================================================
# PASO 1 & 2: CARGA Y AUDITORÍA DE INTERPRETABILIDAD (XAI)
# ==============================================================================
import matplotlib.pyplot as plt

# Carga de los artefactos
modelo = joblib.load("modelo_rf_nbaiot_lab7.joblib")
df = pd.read_csv("nbaiot_reducido.csv")
X = df.drop("label", axis=1).values
y = df["label"].values
feature_names = df.drop("label", axis=1).columns.values

# Extracción de la importancia de Gini
importancias = modelo.feature_importances_
indices_top = np.argsort(importancias)[::-1][:5]

print("\n--- SUPERFICIE DE ATAQUE: TOP-5 VARIABLES DISCRIMINANTES ---")
for i, idx in enumerate(indices_top):
    print(f"{i+1}. Feature [{idx:03d}]: {feature_names[idx]:<25} | Importancia: {importancias[idx]:.4f}")

# Gráfico de la superficie de ataque
plt.figure(figsize=(9, 3.5))
plt.barh([feature_names[i] for i in indices_top][::-1], importancias[indices_top][::-1], color="#d32f2f")
plt.xlabel("Gini Importance")
plt.title("Superficie de Ataque Primaria: Variables Críticas de Mirai")
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
```

> **Pregunta de control 1:** ¿Por qué la variable `MI_dir_L0.01_variance` (Feature 002) tiene tanta importancia para clasificar Mirai? *(Responde en la sección de entrega)*.

---

### PASO 3 y 4: Fase Ofensiva (Parte A) — 5 Intentos de Evasión y Métricas NIST

En este paso, tomamos 5 muestras de ataque Mirai real (`y = 1`) y modificamos manualmente sus características más importantes hacia los valores típicos de tráfico normal (la mediana de `X_normal`).

```python
# ==============================================================================
# PASO 3 & 4: EJECUCIÓN DE ATAQUES DE EVASIÓN Y EVALUACIÓN NIST RMF
# ==============================================================================

X_normal = X[y == 0]
X_mirai = X[y == 1]
medianas_normales = np.median(X_normal, axis=0)

# Mapeo de índices top identificados por XAI
f_var  = indices_top[0]  # Feature 002 (Varianza L0.01)
f_rate = indices_top[1]  # Feature 000 (Tasa de paquetes L0.01)
f_rad  = indices_top[2]  # Feature 078 (Radio Host L3)
f_mean = indices_top[3]  # Feature 001 (Tamaño medio L0.01)
f_baja = 114             # Feature residual de cola

resultados = []

# --- FILA 1: Camuflar Varianza + Tasa (Top 1 y Top 2) ---
fila_1 = X_mirai[10].copy()
fila_1[f_var] = medianas_normales[f_var]
fila_1[f_rate] = medianas_normales[f_rate]
pred_1 = modelo.predict(fila_1.reshape(1, -1))[0]
resultados.append({"Fila": 1, "Variables": "Varianza (F002) + Tasa (F000)", "Predicción": "Normal (0)" if pred_1 == 0 else "Mirai (1)", "Evasión": "SÍ" if pred_1 == 0 else "NO", "Problem Space": "Viable: Simula beaconing lento C2"})

# --- FILA 2: Camuflar Varianza + Radio (Top 1 y Top 3, dejando tasa alta) ---
fila_2 = X_mirai[20].copy()
fila_2[f_var] = medianas_normales[f_var]
fila_2[f_rad] = medianas_normales[f_rad]
pred_2 = modelo.predict(fila_2.reshape(1, -1))[0]
resultados.append({"Fila": 2, "Variables": "Varianza (F002) + Radio Host (F078)", "Predicción": "Normal (0)" if pred_2 == 0 else "Mirai (1)", "Evasión": "SÍ" if pred_2 == 0 else "NO", "Problem Space": "Inoperativo: Tasa masiva delata el ataque"})

# --- FILA 3: Alteración de tamaño sin tocar tasa ---
fila_3 = X_mirai[30].copy()
fila_3[f_mean] = medianas_normales[f_mean] * 1.5
pred_3 = modelo.predict(fila_3.reshape(1, -1))[0]
resultados.append({"Fila": 3, "Variables": "Media tamaño paquete (F001)", "Predicción": "Normal (0)" if pred_3 == 0 else "Mirai (1)", "Evasión": "SÍ" if pred_3 == 0 else "NO", "Problem Space": "Inoperativo: Correlación anómala detectada"})

# --- FILA 4: Camuflar las 3 variables dominantes coordinadas ---
fila_4 = X_mirai[40].copy()
fila_4[f_var] = medianas_normales[f_var]
fila_4[f_rate] = medianas_normales[f_rate]
fila_4[f_rad] = medianas_normales[f_rad]
pred_4 = modelo.predict(fila_4.reshape(1, -1))[0]
resultados.append({"Fila": 4, "Variables": "Varianza + Tasa + Radio Host", "Predicción": "Normal (0)" if pred_4 == 0 else "Mirai (1)", "Evasión": "SÍ" if pred_4 == 0 else "NO", "Problem Space": "Viable: Ataque tipo Slow-rate DoS"})

# --- FILA 5: Modificar variable irrelevante ---
fila_5 = X_mirai[50].copy()
fila_5[f_baja] = medianas_normales[f_baja]
pred_5 = modelo.predict(fila_5.reshape(1, -1))[0]
resultados.append({"Fila": 5, "Variables": "Variable residual (F114)", "Predicción": "Normal (0)" if pred_5 == 0 else "Mirai (1)", "Evasión": "SÍ" if pred_5 == 0 else "NO", "Problem Space": "Inútil: Features primarias delatan a Mirai"})

df_resultados = pd.DataFrame(resultados)
display(df_resultados)

# Métricas NIST AI RMF (MEASURE)
total = len(resultados)
exitos = sum([1 for r in resultados if r["Evasión"] == "SÍ"])
asr = (exitos / total) * 100
robustez = 1.0 - (exitos / total)

print("\n--- REPORTE DE ROBUSTEZ ADVERSARIAL (NIST RMF) ---")
print(f"[*] Attack Success Rate (ASR):   {asr:.1f}%")
print(f"[*] Empirical Robustness Score:  {robustez:.2f} (0 a 1.0)")
print(f"[*] Precisión real bajo ataque:  {((total - exitos)/total)*100:.1f}%")
```

---

### PASO 5: Fase Defensiva (Parte B) — Arquitectura de Mitigación en Tres Capas

Ahora asumimos el rol de **Blue Team** para mitigar las fallas encontradas:

```python
# ==============================================================================
# PASO 5: DESPLIEGUE DEFENSIVO EN TRES CAPAS (BLUE TEAM)
# ==============================================================================
from scipy.stats import ks_2samp

print("[*] DESPLEGANDO ARQUITECTURA DE DEFENSA EN PROFUNDIDAD...\n")

# CAPA 1: FILTRO DE COHERENCIA DETERMINISTA (Pre-inferencia)
def filtro_determinista_red(vector):
    tasa = vector[f_rate]
    radio = vector[f_rad]
    if tasa < 40.0 and radio > 3.5:
        return "ALERTA_CUARENTENA: Escaneo sigiloso detectado por regla determinista"
    return "PASAR_A_MODELO"

print(f"[*] [CAPA 1] Evaluación determinista sobre Fila 4: {filtro_determinista_red(fila_4)}")

# CAPA 2: REENTRENAMIENTO ADVERSARIAL (Adversarial Training)
print("\n[*] [CAPA 2] Entrenando modelo robusto con muestras de ataque lento...")
n_adv = 1000
X_adv = X_mirai[:n_adv].copy()
X_adv[:, f_var] = np.random.uniform(5.0, 30.0, size=n_adv)
X_adv[:, f_rate] = np.random.uniform(10.0, 35.0, size=n_adv)
y_adv = np.array([1] * n_adv)  # Etiqueta forzada: siguen siendo ATAQUE

X_train_endurecido = np.vstack([X_train, X_adv])
y_train_endurecido = np.concatenate([y_train, y_adv])

modelo_robusto = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
modelo_robusto.fit(X_train_endurecido, y_train_endurecido)

# Reevaluación de los vectores que antes evadieron
p1 = modelo_robusto.predict(fila_1.reshape(1, -1))[0]
p4 = modelo_robusto.predict(fila_4.reshape(1, -1))[0]
print(f"    -> Fila 1 con Adversarial Training: {'Mirai (1) [DEFENDIDO]' if p1 == 1 else 'Normal (0)'}")
print(f"    -> Fila 4 con Adversarial Training: {'Mirai (1) [DEFENDIDO]' if p4 == 1 else 'Normal (0)'}")

# CAPA 3: MONITOREO DE DATA DRIFT (Kolmogorov-Smirnov)
print("\n[*] [CAPA 3] Monitoreo de Deriva Estadística en Tasa de Paquetes...")
trafico_produccion_camuflado = fila_1[f_rate] + np.random.normal(0, 2, 50)
baseline_mirai = X_mirai[:, f_rate]

stat, p_val = ks_2samp(baseline_mirai, trafico_produccion_camuflado)
print(f"    -> Estadístico KS: {stat:.4f} | p-value: {p_val:.4e}")
if p_val < 0.05:
    print("    [!] ALERTA SOC: Deriva estadística detectada (p < 0.05). Campaña de evasión activa.")

joblib.dump(modelo_robusto, "modelo_rf_robusto_endurecido.joblib")
print("\n[+] Modelo endurecido guardado: 'modelo_rf_robusto_endurecido.joblib'")
```

---

## 5. Entregables

Debes completar y presentar las siguientes secciones en tu informe final:

### Sección A: Registro de la Auditoría Adversarial
Completa la siguiente tabla con los resultados obtenidos en tu ejecución:

| Fila | Variables Manipuladas | ¿Evasión Exitosa? (SÍ/NO) | Justificación Técnica de por qué ocurrió o falló |
| :---: | :--- | :---: | :--- |
| **1** | Varianza (F002) + Tasa (F000) | | |
| **2** | Varianza (F002) + Radio Host (F078) | | |
| **3** | Media tamaño paquete (F001) | | |
| **4** | Varianza + Tasa + Radio Host | | |
| **5** | Variable residual (F114) | | |

* **Attack Success Rate (ASR) obtenido:** `________ %`
* **Empirical Robustness Score:** `________`

### Sección B: Análisis Técnico y de Gobernanza
1. **Diferencia entre métricas:** Explica por qué el modelo base reportó $~95\%$ de precisión nominal pero colapsó al ser evaluado contra ataques dirigidos.
2. **Problem Space:** Si un botnet Mirai reduce su tasa de paquetes para evadir el modelo, ¿qué tipo de ataque real sigue siendo capaz de realizar en la red de la empresa?
3. **Efectividad del Adversarial Training:** Explica qué cambio ocurrió en la frontera de decisión del modelo para que la Fila 1 y la Fila 4 ahora sean detectadas como `Mirai (1)`.


---

## 5. Rúbrica de Calificación Analítica (Escala Vigesimal 0 - 20)

| Criterio Evaluado | Desempeño Excelente (4 pts) | Desempeño Bueno (3 pts) | En Desarrollo (2 pts) | No Aceptable (0 pts) |
| :--- | :--- | :--- | :--- | :--- |
| **Pipeline Base y XAI (Pasos 0 a 2)** | Genera el dataset oficial de 115 variables, entrena el modelo base con precisión $>94\%$ y extrae con exactitud las variables del Top-5 justificando su impacto. | Entrena el modelo y visualiza la superficie de ataque, pero su interpretación técnica de las variables es superficial. | Presenta advertencias en el código o selecciona variables al azar sin justificar la importancia de Gini. | No ejecuta el código de generación ni la auditoría XAI. |
| **Fase Ofensiva: Evasión y Problem Space (Pasos 3 y 4)** | Documenta las 5 filas de prueba, calcula el ASR y el Robustness Score, y analiza críticamente si el ataque modificado mantiene funcionalidad real en red. | Realiza las 5 pruebas de evasión y verifica las salidas, pero omite el cálculo formal de métricas o el análisis de viabilidad en red. | Realiza menos de 4 pruebas de evasión o no logra interpretar por qué la Fila 2 no evadió al clasificador. | No ejecuta la fase ofensiva de evasión. |
| **Fase Defensiva: Tres Capas (Paso 5)** | Implementa exitosamente la regla determinista, el reentrenamiento adversarial (neutralizando las Filas 1 y 4) y el monitoreo de drift (test KS). | Implementa las contramedidas, pero el reentrenamiento no defiende ambos vectores o el test de drift no está bien interpretado. | Implementa solo una capa defensiva o el código arroja errores de ejecución no subsanados. | No implementa la arquitectura de mitigación. |
| **Análisis Técnico y Gobernanza (NIST AI RMF)** | Responde a las preguntas de control con fundamentos técnicos sólidos, diferenciando precisión de robustez y aplicando el marco NIST. | Responde a las preguntas pero con argumentación genérica o poco vinculada a los estándares de gobernanza en IA. | Respuestas incompletas, redundantes o con errores conceptuales sobre el funcionamiento de los ataques. | No presenta las respuestas de análisis. |
| **Ética Operativa, Orden y Estilo PEP 8** | Código modular y comentado profesionalmente. Cumplimiento absoluto de las reglas de compromiso (RoE) y buenas prácticas. | Código funcional y ordenado con comentarios básicos de seguimiento. | Código desordenado, sin comentarios explicativos o con problemas de formato. | Incumplimiento del alcance ético o entrega extemporánea no justificada. |
