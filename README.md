# Predicción de abandono de clientes en una aseguradora de automóviles

**Proyecto Final – Machine Learning**
Universidad Pedagógica de El Salvador · Facultad de Ingeniería
Docente: Ing. Elvis Martínez · Fecha: 26 de noviembre de 2026

Sistema inteligente que estima la probabilidad de que un cliente abandone una aseguradora de automóviles (empresa hipotética, **datos simulados**), la clasifica en riesgo bajo, medio o alto, sugiere una acción comercial y estima el ahorro según a quién se contacte.

🔗 **Aplicación web:** https://proyectofinalchurnseguros-577scawyv4zmpamibnrttb.streamlit.app/

> ⚠️ Los datos fueron generados con una regla artificial. El proyecto valida la **metodología**; no describe el comportamiento de clientes de una aseguradora real.

---

## 👥 Integrantes

| Alumno | Carnet | Participación |
| --- | --- | --- |
| García Ramos, Melvin Alexander | GR-67963-24 | 20 % |
| Soriano Elías, Fernando Miguel | ES-67880-24 | 20 % |
| Vásquez Santos, Josué Lisandro | VS-66345-24 | 20 % |
| Calderón Maldonado, Bryan Jonathan | CM-60454-21 | 20 % |
| Arce Solis, Carlos Ernesto | AS-67891-24 | 20 % |
| **Total** | | **100 %** |

---

## 🎯 ¿Qué hace?

1. **¿Quién está en riesgo?** Calcula una probabilidad de abandono y un nivel (bajo, medio, alto).
2. **¿Por qué?** Muestra los datos que más suben o bajan el riesgo de cada cliente.
3. **¿Qué hacemos y conviene hacerlo?** Sugiere una acción y estima el ahorro neto según el umbral de contacto.

| Nivel | Probabilidad | Acción sugerida |
| --- | --- | --- |
| Alto | ≥ 60 % | Llamada de un asesor en 48 horas y oferta de retención |
| Medio | 35 % a 60 % | Encuesta de satisfacción o beneficio en la renovación |
| Bajo | < 35 % | Sin acción especial |

## 🖥️ La aplicación web (3 pestañas)

- **Un cliente:** ingresa los datos y obtiene probabilidad, nivel, acción y factores explicativos.
- **Lista de clientes (Excel):** sube un `.xlsx` o `.csv` y descarga la lista ordenada por riesgo.
- **Rendimiento y valor para el negocio:** comparación de modelos, variables más importantes y ahorro estimado según el umbral.

## 🗂️ Datos

Base simulada de **3,000 clientes**, con 10 variables y la variable objetivo `abandono` (1 = se fue, 0 = permanece). Abandona el **31 %**.

| Variable | Descripción |
| --- | --- |
| `edad` | Edad del cliente (18 a 75 años) |
| `antiguedad_anios` | Años como cliente |
| `tipo_cobertura` | Básica, Intermedia o Completa |
| `prima_mensual` | Pago mensual en dólares |
| `pagos_atrasados` | Pagos atrasados en el último año |
| `accidentes` | Accidentes registrados |
| `reclamaciones` | Reclamaciones presentadas |
| `satisfaccion` | Encuesta, de 1 (muy mala) a 5 (excelente) |
| `contactos_servicio` | Contactos con servicio al cliente |
| `renovaciones` | Renovaciones de la póliza |
| `abandono` | Objetivo: 1 = abandona, 0 = permanece |

## 🧠 Metodología

- **Tipo de problema:** aprendizaje supervisado, clasificación binaria.
- **Algoritmos comparados:** Regresión Logística, Árbol de Decisión, Random Forest y XGBoost (la app compara los tres últimos sin el árbol).
- **Preparación:** estandarización de variables numéricas y codificación *one-hot* de la cobertura, dentro de un `Pipeline`.
- **Evaluación:** validación cruzada estratificada de 5 grupos y métrica ROC-AUC. En el cuaderno se reserva además 20 % (600 clientes) como prueba final.
- **Ajuste:** `RandomizedSearchCV` con 15 combinaciones para XGBoost.
- **Calibración:** `CalibratedClassifierCV` (método sigmoide) para que las probabilidades sean interpretables.
- **Umbral según costos:** el ahorro se calcula con costo de contacto de US$ 60 y éxito de retención de 20 % (supuestos).

## 📊 Resultados principales

ROC-AUC con validación cruzada (cuaderno, 2,400 clientes):

| Modelo | ROC-AUC |
| --- | --- |
| Regresión Logística | **0.762** |
| XGBoost | 0.753 |
| Random Forest | 0.746 |
| Árbol de Decisión | 0.705 |

- Los tres primeros rinden de forma prácticamente equivalente; la Regresión Logística gana porque los datos se simularon con una regla de tipo logístico.
- Variables más influyentes: **satisfacción**, **pagos atrasados** y **prima mensual**.
- Con umbral de 0.35, el ahorro neto estimado fue de **US$ 32,653** frente a US$ 26,052 con el umbral de 0.50 (+25 %).

## ▶️ Cómo ejecutarlo

**Opción 1 – En línea:** abrir el enlace de la aplicación web.

**Opción 2 – En el computador:**

```bash
pip install -r requirements.txt
streamlit run app.py
```

`app.py`, `requirements.txt` y `Base_Datos_Simulada_Seguros_Auto.xlsx` deben estar en la misma carpeta. Si no encuentra el Excel, la app genera datos simulados equivalentes.

**Cuaderno:** abrir `Proyecto_Prediccion_Abandono_Seguros_v2.ipynb` en Google Colab y ejecutar *Entorno de ejecución → Ejecutar todo*.

## 📁 Contenido del repositorio

| Archivo | Descripción |
| --- | --- |
| `app.py` | Aplicación web en Streamlit |
| `Proyecto_Prediccion_Abandono_Seguros_v2.ipynb` | Cuaderno con el entrenamiento y la evaluación |
| `Base_Datos_Simulada_Seguros_Auto.xlsx` | Base de 3,000 clientes simulados |
| `modelo_churn_seguros.joblib` | Modelo guardado desde el cuaderno |
| `requirements.txt` | Dependencias |

## ⚠️ Limitaciones

- Datos simulados con una regla artificial: no se pueden generalizar a una aseguradora real.
- No se validó con datos de otro periodo.
- El costo de contacto y el éxito de retención son supuestos.
- Una probabilidad alta indica riesgo, no la certeza de que el cliente se irá.

## 🔭 Trabajo futuro

Repetir el estudio con datos reales y anonimizados, incorporar encuestas reales, validar con un periodo posterior, medir en campo el costo y el éxito de las acciones de retención y reentrenar el modelo periódicamente.

## 🛠️ Tecnologías

Python · scikit-learn · XGBoost · pandas · NumPy · matplotlib · seaborn · Streamlit · Google Colab · GitHub
