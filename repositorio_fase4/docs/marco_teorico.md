# Marco teórico: funciones de densidad de probabilidad y Machine Learning

**Proyecto:** IA generativa y LLM en la gestión empresarial · **Curso:** Métodos Cuantitativos y Cualitativos para los Negocios (107071) · **Fase 4**

Este documento fundamenta los dos conceptos que sostienen el análisis predictivo del proyecto: las funciones de densidad de probabilidad (PDF) y el aprendizaje automático (*machine learning*, ML). Cada concepto se presenta primero desde la teoría y después se conecta con lo que se hizo en el notebook y con sus resultados.

---

## 1. Funciones de densidad de probabilidad (PDF)

### 1.1 Concepto

Una variable aleatoria continua $X$ se describe mediante su **función de densidad de probabilidad** $f(x)$, que cumple $f(x) \ge 0$ y $\int_{-\infty}^{\infty} f(x)\,dx = 1$. La densidad no es una probabilidad puntual: la probabilidad de que $X$ caiga en un intervalo se obtiene como el área bajo la curva,

$$P(a \le X \le b) = \int_a^b f(x)\,dx .$$

Dos funciones derivadas son útiles para el análisis de negocio. La **función de distribución acumulada** $F(x)=P(X\le x)$ indica qué proporción de casos queda por debajo de un valor, y la **función de supervivencia** $S(x)=1-F(x)$ indica la probabilidad de superarlo. Esta última permite responder preguntas de decisión como "¿qué proporción de artículos alcanza al menos 50 citas?".

Cuando la variable es un conteo (por ejemplo, el número de artículos publicados en un año) se usa una distribución discreta; la más habitual es la de **Poisson**, $P(N=k)=e^{-\lambda}\lambda^k/k!$, donde $\lambda$ es el nivel esperado del conteo.

### 1.2 Distribuciones consideradas

| Distribución | Idea central | Cuándo es útil |
|---|---|---|
| **Lognormal** | El logaritmo de $X$ sigue una normal. Surge cuando el valor resulta de efectos que se multiplican. | Datos positivos, asimétricos y de cola larga (Limpert et al., 2001). |
| **Gamma** | Familia flexible para valores positivos, con forma y escala. | Tiempos de espera y magnitudes positivas con asimetría moderada. |
| **Weibull** | Generaliza la exponencial con una tasa que puede crecer o decrecer. | Tiempos hasta un evento y colas más ligeras o más pesadas. |
| **Exponencial** | Un solo parámetro; tasa constante. | Línea base simple. |

### 1.3 Estimación y selección del modelo

Los parámetros se estiman por **máxima verosimilitud**: se eligen los valores que hacen más probable haber observado los datos. Para comparar distribuciones que explican los mismos datos se usa el **criterio de información de Akaike** (Akaike, 1974),

$$\mathrm{AIC} = 2k - 2\ln \hat{L},$$

donde $k$ es el número de parámetros y $\hat{L}$ la verosimilitud máxima. Un AIC menor indica mejor equilibrio entre ajuste y complejidad, y la diferencia $\Delta\mathrm{AIC}$ frente al mejor modelo permite ver cuánto peor son los demás. Como complemento descriptivo se usa el estadístico de Kolmogorov-Smirnov, que mide la distancia máxima entre la distribución empírica y la ajustada.

### 1.4 PDF y simulación de Monte Carlo

Cuando un pronóstico depende de parámetros inciertos, un único número oculta el riesgo. El **método de Monte Carlo** (Metropolis y Ulam, 1949) repite muchas veces un experimento aleatorio para aproximar la distribución de un resultado. Aquí se simulan dos fuentes de incertidumbre: la de los parámetros del modelo (que se estiman con solo cuatro años de datos) y la del conteo, que se modela con Poisson. El resultado es una PDF del número de artículos futuros, de la que se leen medianas, intervalos de probabilidad y la probabilidad de superar un umbral.

### 1.5 Aplicación en este proyecto

**Citas por artículo.** Las citas en la literatura científica son muy desiguales: la mayoría de los trabajos recibe pocas y unos pocos concentran el impacto, lo que genera distribuciones asimétricas de cola larga (Radicchi et al., 2008). En el corpus de 897 artículos el 42,5 % no tiene citas, la mediana es 1, la media 7,68 y el máximo 283. Por eso se modeló en dos partes: la probabilidad de cero citas y una PDF para las citas positivas.

De las cuatro distribuciones evaluadas, la **lognormal** obtuvo el menor AIC (3.432,6), seguida por la Weibull con $\Delta\mathrm{AIC}=137{,}7$. Con ella se estima que el 18,3 % de los artículos alcanza 10 citas o más (17,4 % observado). El ajuste tiene una limitación: en la cola extrema subestima la frecuencia real (para 50 citas o más estima 2,4 % frente a 4,0 % observado), por lo que debe usarse como descripción general y no para predecir artículos excepcionales. Además, las citas son conteos discretos y aquí se aproximan con una distribución continua.

**Pronóstico de publicaciones.** La PDF del número de artículos en 2027, obtenida por Monte Carlo, resume la incertidumbre del pronóstico. Su amplitud (por ejemplo, entre 407 y 2.988 artículos con un 90 % de probabilidad en el escenario base) es en sí misma un resultado: indica que cuatro años de datos no bastan para una predicción precisa.

---

## 2. Machine Learning

### 2.1 Concepto

El aprendizaje automático estudia algoritmos que mejoran su desempeño en una tarea a partir de la experiencia (Mitchell, 1997). En el **aprendizaje supervisado**, el modelo aprende la relación entre variables de entrada y una variable objetivo conocida. Si la variable objetivo es numérica, como el número de publicaciones, el problema es de **regresión**; si es una categoría, como el sentimiento, es de **clasificación** (Raschka et al., 2023).

La idea de fondo es minimizar una **función de pérdida** que mide el error del modelo sobre los datos de entrenamiento (Zhang et al., 2023). El riesgo principal es el **sobreajuste**: un modelo que memoriza el entrenamiento y falla con datos nuevos. Por eso la **generalización** se evalúa con datos que el modelo no vio durante el ajuste (Raschka et al., 2023; Zhang et al., 2023; Hastie et al., 2009).

### 2.2 Modelos de este proyecto

**Regresión sobre el logaritmo (log-lineal y log-cuadrática).** Si el crecimiento es multiplicativo, el logaritmo del conteo es aproximadamente lineal en el tiempo: $\ln y_t = a + b\,t$ (exponencial). Añadir el término $c\,t^2$ permite que la tasa de crecimiento se frene o se acelere (escenario "amortiguado").

**Modelo lineal generalizado de Poisson.** Los modelos lineales generalizados (Nelder y Wedderburn, 1972) extienden la regresión a variables que no son normales. En el caso de conteos se usa una distribución de Poisson y un enlace logarítmico, $\ln E[y]=\beta_0+\beta_1 t$, estimado por máxima verosimilitud. Es un modelo estadístico y a la vez un algoritmo de ML de la biblioteca scikit-learn (Pedregosa et al., 2011).

**Random Forest.** Un bosque aleatorio (Breiman, 2001) combina muchos árboles de decisión entrenados con muestras distintas y promedia sus predicciones. Funciona bien con relaciones no lineales, pero sus predicciones son constantes por tramos y **no pueden superar el rango de valores vistos en el entrenamiento**, por lo que no sirve para extrapolar una tendencia creciente. Se incluyó deliberadamente como línea base para mostrar esa limitación.

**Transformers y BERT para el sentimiento.** El análisis de sentimiento usa un modelo BERT multilingüe (Devlin et al., 2019), basado en la arquitectura Transformer (Vaswani et al., 2017) y preentrenado con grandes volúmenes de texto. Se usó mediante **aprendizaje por transferencia**, sin reentrenarlo, para asignar de 1 a 5 estrellas a cada resumen. Su limitación es el cambio de dominio: se ajustó con reseñas de productos y no con textos académicos.

### 2.3 Evaluación con pocos datos

Con una serie de solo cuatro puntos anuales no es posible separar un conjunto de prueba grande. Se aplicó una **validación hacia adelante** (*backtesting*), propia de las series de tiempo (Hyndman y Athanasopoulos, 2021): se entrenó con 2023-2025 y se predijo 2026, comparando con el valor anualizado (612 artículos). El error porcentual fue:

| Modelo | Predicción 2026 | Error |
|---|---|---|
| Exponencial (log-lineal) | 868 | +41,8 % |
| Amortiguado (log-cuadrático) | 475 | −22,5 % |
| Poisson GLM (ML) | 772 | +26,0 % |
| Random Forest (ML) | 193 | −68,4 % |

El modelo amortiguado fue el de menor error y se adoptó como escenario base, mientras que el exponencial se conserva como escenario optimista. Hay que leer este resultado con cautela: es una sola partición con tres datos de entrenamiento y constituye evidencia débil. El Random Forest confirma que los modelos de árboles no extrapolan.

### 2.4 Integración con la toma de decisiones

La combinación de ambos enfoques sustituye una predicción única por **escenarios con probabilidades**. En el proyecto, la probabilidad de que 2027 supere la producción anualizada de 2026 es del 92 % en el escenario amortiguado y del 98 % en el exponencial, pero el tamaño del crecimiento es muy incierto. Esta información es la que se lleva al dashboard y la que se entrega al modelo de lenguaje para que su interpretación estratégica se apoye en cifras verificables y no en afirmaciones sin sustento (Hoque y Islam, 2024).

---

## Referencias

Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control, 19*(6), 716-723.

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32.

Devlin, J., Chang, M.-W., Lee, K., y Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. En *Proceedings of NAACL-HLT 2019* (pp. 4171-4186). Association for Computational Linguistics.

Hastie, T., Tibshirani, R., y Friedman, J. (2009). *The elements of statistical learning: Data mining, inference, and prediction* (2.a ed.). Springer.

Hoque, E., y Islam, M. S. (2024). *Natural language generation for visualizations: State of the art, challenges and future directions* [Preprint]. arXiv. https://doi.org/10.48550/arXiv.2409.19747

Hyndman, R. J., y Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3.a ed.). OTexts. https://otexts.com/fpp3/

Limpert, E., Stahel, W. A., y Abbt, M. (2001). Log-normal distributions across the sciences: Keys and clues. *BioScience, 51*(5), 341-352.

Metropolis, N., y Ulam, S. (1949). The Monte Carlo method. *Journal of the American Statistical Association, 44*(247), 335-341.

Mitchell, T. M. (1997). *Machine learning*. McGraw-Hill.

Nelder, J. A., y Wedderburn, R. W. M. (1972). Generalized linear models. *Journal of the Royal Statistical Society: Series A, 135*(3), 370-384.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., y Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.

Radicchi, F., Fortunato, S., y Castellano, C. (2008). Universality of citation distributions: Toward an objective measure of scientific impact. *Proceedings of the National Academy of Sciences, 105*(45), 17268-17272.

Raschka, S., Liu, Y., y Mirjalili, V. (2023). *Machine learning con PyTorch y Scikit-Learn* (1.a ed.). Marcombo. https://elibro-net.bibliotecavirtual.unad.edu.co/es/lc/unad/titulos/281644

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., y Polosukhin, I. (2017). Attention is all you need. En *Advances in Neural Information Processing Systems 30* (pp. 5998-6008).

Zhang, A., Lipton, Z. C., Li, M., y Smola, A. J. (2023). *Dive into deep learning*. Cambridge University Press. https://d2l.ai/d2l-en.pdf
