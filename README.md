# IA generativa y LLM en la gestión empresarial: dashboard de inteligencia de negocios

Flujo analítico reproducible que integra **bibliometría, minería de texto (NLP), estadística (PDF), machine learning y un LLM local** para identificar tendencias en la literatura científica sobre IA generativa aplicada a la empresa y fundamentar decisiones estratégicas.

**Curso:** Métodos Cuantitativos y Cualitativos para los Negocios (107071) · Universidad Nacional Abierta y a Distancia (UNAD)
**Actividad:** Fase 4 · Diseño y construcción de dashboard de inteligencia de negocios

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/WilberCala/ia-generativa-negocios-dashboard/blob/main/notebooks/fase4_dashboard.ipynb)

## Autores

- Wilber Jaime Cala Nuñez
<!-- Agregar aquí solo a los integrantes del grupo que hayan participado con aportes. -->

---

## 1. Problemática de negocio

Las organizaciones, en especial las pymes, quieren adoptar IA generativa, pero enfrentan cuatro barreras identificadas en la literatura: **calidad y sesgos** de los resultados, **riesgos éticos y de privacidad**, **falta de capacidades internas** y **ausencia de marcos de gestión** consolidados.

**Pregunta de decisión:** ¿cuánto crece el interés científico en este campo, qué tono predomina en la literatura y qué estrategia debe seguir una organización para adoptar la IA generativa de forma gradual y responsable?

## 2. Datos

| Elemento | Descripción |
|---|---|
| Fuente | Scopus, a través de la Biblioteca Virtual UNAD |
| Fecha de exportación | 19 de noviembre de 2026 |
| Corpus | 897 artículos (2023-2026; la ecuación incluía 2022, pero no hay documentos de ese año) |
| Corpus analizado | `data/resultados_sentimiento.csv`: 897 artículos, exportación del 19-nov-2026 con Biblioshiny (campos de Scopus más sentimiento) |
| Mapa temático y red | `data/Thematic_Map_Clusters_2026-11-19.xlsx` y `data/CoWord_Network_2026-11-19.xlsx`, exportados de Biblioshiny |
| Exportación original | `data/scopus_export_reparado.csv`: descarga directa de Scopus del 4-dic-2026 con la misma ecuación, 936 registros. Se restauró el formato CSV (el archivo se había guardado desde una hoja de cálculo); el contenido no se modificó. La diferencia con el corpus se debe a documentos indexados después del 19 de noviembre |

**Ecuación de búsqueda:**

```
TITLE-ABS-KEY ( ( "generative ai" OR "generative artificial intelligence"
OR "chatgpt" OR "large language models" OR "llm" )
AND ( "business management" OR "corporate strategy" OR "enterprise"
OR "business model" OR "organizational adoption" ) )
AND ( LIMIT-TO ( SUBJAREA , "COMP" ) OR LIMIT-TO ( SUBJAREA , "ENGI" )
OR LIMIT-TO ( SUBJAREA , "DECI" ) OR LIMIT-TO ( SUBJAREA , "BUSI" ) )
AND ( LIMIT-TO ( DOCTYPE , "ar" ) ) AND PUBYEAR > 2021 AND PUBYEAR < 2027
```

> Los datos exportados de Scopus están sujetos a los términos de uso de la base. Se incluyen solo con fines académicos.

## 3. Estructura del repositorio

```
├── README.md
├── requirements.txt
├── data/                  # corpus y exportaciones de Biblioshiny
├── notebooks/
│   └── fase4_dashboard.ipynb
├── docs/
│   └── marco_teorico.md   # fundamentación de PDF y machine learning
└── outputs/               # se genera al ejecutar el notebook
    ├── dashboard.pdf
    ├── hallazgos.json, prompt_llm.txt, analisis_llm.txt, interpretacion_llm.txt
    ├── estrategias_kpis.csv
    └── fig_*.png y tablas .csv
```

## 4. Flujo analítico

| Parte | Paso de la guía | Qué hace |
|---|---|---|
| 1 | Paso 3 | Carga el corpus y lo verifica contra la Fase 3 |
| 2 | Paso 6 | Sentimiento con BERT multilingüe (1-5 estrellas) y pruebas estadísticas |
| 3 | Paso 7 | Serie de tiempo, modelos de pronóstico, validación hacia adelante, Monte Carlo y PDF de las citas |
| 4 | Paso 8 | Consolida los hallazgos, construye el prompt con cifras reales y ejecuta Qwen2.5-3B-Instruct |
| 5 | Pasos 9 y 10 | Estrategias de negocio y KPIs |
| 6 | Paso 8 | Genera el dashboard en PDF |

El análisis bibliométrico (mapa temático y red de co-ocurrencia de palabras clave) se realizó con **Bibliometrix/Biblioshiny** en la Fase 3 y sus exportaciones se integran aquí.

## 5. Cómo ejecutarlo

### En Google Colab (recomendado)

1. Abra `notebooks/fase4_dashboard.ipynb` en Colab (botón de arriba).
2. Active la GPU: *Entorno de ejecución → Cambiar tipo de entorno → GPU*. Se necesita para el LLM.
3. Ejecute todo. Cuando lo pida, suba los tres archivos de `data/`.
4. Descargue `outputs/dashboard.pdf`.

### En local

```bash
git clone https://github.com/WilberCala/ia-generativa-negocios-dashboard.git
cd ia-generativa-negocios-dashboard
pip install -r requirements.txt
jupyter notebook notebooks/fase4_dashboard.ipynb
```

Sin GPU el notebook funciona completo, salvo la celda de Qwen: se omite y guarda el prompt en `outputs/prompt_llm.txt`. En ese caso el cuadro del LLM del dashboard muestra un aviso de pendiente en lugar de texto.

**Parámetros útiles** (primera celda de código): `RECALCULAR_BERT = True` vuelve a calificar el sentimiento con BERT; `HORIZONTE`, `N_SIM` y `FECHA_EXPORTACION` controlan el pronóstico. La semilla (`SEED = 42`) fija los resultados de la simulación.

## 6. Resultados principales

| Tema | Resultado |
|---|---|
| Producción | 22 (2023), 88 (2024), 245 (2025) y 542 (2026, parcial; unos 612 anualizado). El crecimiento se desacelera: ×4,0, ×2,8 y ×2,5 |
| Sentimiento | 83,7 % positivo, 6,6 % neutro y 9,7 % negativo; promedio de 3,80 sobre 5. Varía entre años (Kruskal-Wallis, p = 0,004), aunque con diferencias pequeñas |
| Sentimiento y citas | Asociación débil pero significativa (Spearman ρ = 0,11, p = 0,001) |
| Citas | 42,5 % de los artículos sin citas; mediana 1; máximo 283. La lognormal es la PDF que mejor se ajusta |
| Pronóstico 2027 | Escenario base (amortiguado): mediana ≈ 1.136 artículos, rango 90 % de 407 a 2.988. Escenario exponencial: mediana ≈ 2.041 (1.083 a 3.763) |
| Validación del pronóstico | Error al predecir 2026: exponencial +41,8 %, amortiguado −22,5 %, Poisson GLM +26,0 %, Random Forest −68,4 % |

Detalle en [`docs/marco_teorico.md`](docs/marco_teorico.md) y en `outputs/dashboard.pdf`.

## 7. Estrategias y KPIs

| Barrera | Estrategia | KPI |
|---|---|---|
| Calidad y sesgos | Piloto con humano en el circuito y lista de verificación | Tasa de error detectado en revisión |
| Ética y privacidad | Política de uso responsable y clasificación de datos | Cobertura de gobierno de datos |
| Capacidades internas | Formación por rol y comunidad de práctica | Adopción activa |
| Marcos de gestión | Adopción gradual en tres etapas con criterios de paso | Éxito de pilotos |
| Valor e impacto | Medición frente a una línea base | Retorno del piloto |
| Vigilancia tecnológica | Observatorio trimestral con este mismo análisis | Desviación del pronóstico |

Los números entre corchetes (por ejemplo, [2], [6]) remiten a los artículos del Anexo A del informe de la Fase 3. Las fórmulas y metas sugeridas están en `outputs/estrategias_kpis.csv` y en la página 3 del dashboard. Las metas son sugerencias que deben ajustarse con cada organización.

## 8. Limitaciones

- La serie anual tiene **4 puntos** y 2026 está incompleto (anualizado con un supuesto lineal): los pronósticos son indicativos y la validación usa una sola partición.
- El modelo de sentimiento se entrenó con reseñas de productos y puede sobreestimar lo positivo en textos académicos. El corpus incluye 79 artículos *in press* y 39 en idiomas distintos del inglés.
- El LLM es pequeño (3.000 millones de parámetros). Su texto debe contrastarse con las fuentes; el notebook avisa de las cifras que no aparecen en el prompt.
- La PDF lognormal subestima la cola extrema de las citas.
- La base es solo Scopus; otras bases podrían cambiar los resultados.
- El archivo original de Scopus es posterior al corpus analizado y contiene 39 registros más, principalmente de 2026.

## 9. Requisitos de la entrega y dónde encontrarlos

| Requisito de la guía | Dónde está |
|---|---|
| Datos de Scopus | `data/` |
| NLP: calificación de sentimiento | Parte 2 del notebook; columnas `estrellas`, `confianza` y `sentimiento` |
| ML: modelo predictivo | Parte 3 del notebook (Poisson GLM, Random Forest y regresiones log-lineales) |
| Dashboard: gráficas en PDF | `outputs/dashboard.pdf` (se genera en la Parte 6) |
| LLM: cuadro de interpretación estratégica | Página 1 y 2 de `outputs/dashboard.pdf`; texto en `outputs/interpretacion_llm.txt` (se genera en la Parte 4 con GPU) |
| GitHub: repositorio público con README | Este repositorio |

## 10. Uso de herramientas de inteligencia artificial

En este proyecto se usó IA generativa de dos maneras distintas.

**1. Como componente del análisis (requisito de la guía).** El notebook ejecuta el modelo de lenguaje Qwen2.5-3B-Instruct para generar una interpretación estratégica de los gráficos, y el modelo BERT multilingüe `nlptown/bert-base-multilingual-uncased-sentiment` para calificar el sentimiento de los resúmenes. La respuesta original de Qwen se conserva sin cambios en `outputs/analisis_llm.txt`. El texto que aparece en el dashboard (`outputs/interpretacion_llm.txt`) fue revisado y corregido manualmente tras contrastarlo con los datos: se corrigieron el escenario de pronóstico, la descripción de la tendencia del sentimiento y la sección de límites, y se añadieron las citas a los artículos.

**2. Como apoyo en el desarrollo y la redacción.** Se usó un asistente de IA generativa (Claude, de Anthropic) para estructurar el flujo analítico, escribir el código del notebook, redactar borradores del marco teórico (`docs/marco_teorico.md`), del README y de la tabla de estrategias y KPIs, y revisar el texto generado por Qwen. Se definió el tema y el corpus (Fase 3), ejecutó el notebook en Google Colab con GPU T4 y revisó los resultados.

**Verificación.** Las cifras del dashboard provienen de la ejecución del notebook sobre los datos incluidos en este repositorio. Los textos generados con IA se contrastaron con esas cifras.

**Alcance.** Los modelos de lenguaje pueden cometer errores, especialmente uno pequeño como Qwen de 3.000 millones de parámetros. Por eso su texto se trata como borrador y no como resultado: las cifras y conclusiones del proyecto son las que salen del código y de los datos.
Cómo agregarla

## 11. Referencias principales

Aria, M., y Cuccurullo, C. (2017). bibliometrix: An R-tool for comprehensive science mapping analysis. *Journal of Informetrics, 11*(4), 959-975.

Devlin, J., Chang, M.-W., Lee, K., y Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT 2019*, 4171-4186.

Raschka, S., Liu, Y., y Mirjalili, V. (2023). *Machine learning con PyTorch y Scikit-Learn* (1.a ed.). Marcombo.

Zhang, A., Lipton, Z. C., Li, M., y Smola, A. J. (2023). *Dive into deep learning*. Cambridge University Press. https://d2l.ai/d2l-en.pdf

La lista completa del marco teórico está en [`docs/marco_teorico.md`](docs/marco_teorico.md).
