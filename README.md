# Sistema de Recomendación con PySpark — Amazon Reviews (Electronics)

**Big Data Analytics con Spark · ITBA · 1Q2026**
**Grupo:** Lucía Zapata (legajo 59504) · Santiago Minoyetti Esmerode (legajo: 61669)


## Dataset

Amazon Reviews 2023 (McAuley Lab), categoría **Electronics**: 43.365.426 interacciones, 18.286.191 usuarios, 1.609.860 ítems. Se trabaja sobre un subconjunto filtrado por k-core iterativo (usuarios con 5–50 reseñas, ítems con ≥20 interacciones), que converge en 499.989 interacciones, 58.500 usuarios y 86.636 ítems.

## Cómo ejecutar el notebook

1. Abrir `notebook.ipynb` en **Google Colab**.
2. Activar GPU: `Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU` (acelera el entrenamiento de Two-Tower).
3. `Entorno de ejecución → Ejecutar todo`. Va a pedir autorización para montar Google Drive: ahí se persisten los crudos descargados (~3-4 GB, una sola vez) y cada checkpoint intermedio en Parquet — ver "Por qué la persistencia en Parquet es clave" abajo.
4. El flag `DEV_MODE` (celda de parámetros, Sección 0) controla el volumen de datos — ver "`DEV_MODE`: True vs. False" abajo.
5. Tiempo total de la corrida completa (`DEV_MODE = False`): ~183 minutos, dominado por el entrenamiento de Two-Tower (~56 min).

Dependencias (instaladas automáticamente por el notebook si corre en Colab): `pyspark==3.5.1`, `torch`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `requests`, Java 17.

### `DEV_MODE`: True vs. False

Se define en la celda de parámetros de la Sección 0 (`### Parámetros globales, persistencia y workflow`):

```python
DEV_MODE = False   # cambiar acá y volver a correr desde la Sección 0
```

- **`True`** → muestreo determinístico (~5% de usuarios, hash de `user_id`, estable entre corridas) antes del k-core. Todo el pipeline corre en minutos. Conviene para verificar rápido que el código funciona: un cambio de celda, una corrección de bug, probar una variante de modelo.
- **`False`** → dataset completo. Es la única forma de verificar que el pipeline soporta el volumen real de datos (shuffles, memoria, tiempos de Spark y de entrenamiento a escala). **Es el modo usado para la entrega.**

Como cambia la muestra de base, no conviene mezclar checkpoints de Drive de una corrida en `True` con otra en `False` dentro de la misma carpeta (`BASE_DIR`).

### Por qué la persistencia en Parquet es clave

Colab no garantiza cuánto dura una sesión con GPU: el límite de uso varía según demanda, plan y horario, y puede cortar la sesión sin aviso. Con el pipeline completo (`DEV_MODE = False`) tardando ~183 minutos, perder la sesión a mitad de camino sin checkpoints obligaría a recomputar todo desde cero — incluyendo etapas costosas como el filtrado k-core (~18 min) o la descarga del dataset (~3-4 GB).

Por eso cada etapa se persiste en **Parquet** sobre Google Drive (`/content/drive/MyDrive/TP2_BigData`): los crudos descargados, el resultado del k-core, train/test/features/negativos, etc. Al reconectar una sesión nueva alcanza con volver a montar Drive — los checkpoints ya están ahí.

### Qué secciones hay que correr siempre, y cuáles se pueden saltear

| Sección | ¿Siempre? | Por qué |
|---|---|---|
| 0 — Configuración del entorno | Sí | Instala Java/PySpark, define `DEV_MODE`, monta Drive y define `cronometro()`. Liviana (segundos). |
| 1 — SparkSession | Sí | Crea `spark`; nada corre después sin él. Liviana. |
| 2 — Descarga del dataset | Sí, pero barata si ya se descargó | `descargar()` no vuelve a bajar el archivo si ya existe en Drive, pero la celda define `RATINGS_GZ`/`META_GZ`, que usa la Sección 3. |
| 3 — Ingesta y k-core | **Se puede saltear** una vez corrida en esa sesión de Drive | La celda `3-shortcut`, al inicio de la sección, detecta si los checkpoints (`ratings_raw.parquet`, `interactions.parquet`, `items.parquet`) ya existen. Si existen, recalcula solo las estadísticas desde Parquet (rápido) y avisa que se puede saltar a la Sección 4 sin correr 3a-3e (que incluyen el k-core, ~18 min). Si no existen, no hace nada y 3a-3e corren normal. |
| 4 — EDA | Sí, pero rápida | Relee `df_int`/`df_meta` directo de los Parquet de la Sección 3 (no depende de variables en memoria). No tiene nada costoso para saltear. |
| 5 — Preprocesamiento y negative sampling | **Se puede saltear** una vez corrida en esa sesión de Drive | La celda `5-shortcut`, al inicio de la sección, detecta si los 6 checkpoints (`train.parquet`, `test.parquet`, `user_features.parquet`, `item_features.parquet`, `negatives_a.parquet`, `negatives_b.parquet`) ya existen. Si existen, recalcula solo conteos desde Parquet y avisa que se puede saltar a la Sección 6 sin correr 5a-5g. Si no existen, no hace nada y 5a-5g corren normal. |
| 6 — ALS | Sí | Relee train/test directo de Parquet; el costo está en el grid search, no en la carga. |
| 7 — Two-Tower | Sí | Etapa más costosa (~56 min de entrenamiento); no hay checkpoint de modelo entrenado. |
| 8 — Comparación, ablation, PCA, benchmark | Sí | Depende de resultados en memoria de 6 y 7. |
| 9 — Escalabilidad | Sí | Independiente, se corre una sola vez al final. |

**Cómo saltear secciones:** si los checkpoints ya están en Drive, `Ejecutar todo` no ahorra tiempo (igual ejecuta todas las celdas en orden). Conviene correr manualmente:

- Sección 0 → 1 → 2 → `3-shortcut` → confirmar "✅ Checkpoints de Sección 3 encontrados…" → seguir directo en la Sección 4.
- Sección 4 → `5-shortcut` → confirmar "✅ Checkpoints de Sección 5 encontrados…" → seguir directo en la Sección 6.

En cada caso, seleccionar el rango de celdas a omitir y avanzar con `Shift+Enter` desde la celda shortcut correspondiente.

## Estructura del notebook

| Sección | Contenido |
|---|---|
| 0 | Configuración del entorno, parámetros globales y persistencia |
| 1 | SparkSession |
| 2 | Descarga del dataset y estrategia de carga |
| 3 | Ingesta y subconjunto justificado (k-core) |
| 4 | EDA |
| 5 | Preprocesamiento y negative sampling |
| 6 | ALS — baseline colaborativo |
| 7 | Two-Tower — modelo con features |
| 8 | Comparación de modelos, ablation, PCA y benchmark |
| 9 | Sección de escalabilidad |

## Resultados principales

Two-Tower supera a ALS en todas las métricas de ranking evaluadas (Precision/Recall/NDCG @5, @10, @20); por ejemplo NDCG@10: ALS 0,0002 vs. Two-Tower 0,0064. El detalle completo, la justificación de cada decisión de modelado y la sección de escalabilidad están en `informe.pdf`.
