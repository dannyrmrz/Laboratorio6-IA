# Laboratorio: Incertidumbre  
## Análisis Exploratorio y Preprocesamiento de Datos — Spam vs Ham

---

## 1. Introducción Teórica

### ¿Qué son los mensajes spam y ham?

Los **mensajes ham** son mensajes de correo electrónico o SMS legítimos, es decir, comunicaciones que el destinatario desea recibir. Provienen de remitentes conocidos o de servicios suscritos voluntariamente, y su contenido es relevante para quien los recibe.

Los **mensajes spam**, por el contrario, son mensajes no solicitados enviados masivamente sin el consentimiento del destinatario. Su propósito suele ser publicidad engañosa, fraude, phishing o distribución de malware. Son reconocibles por promesas exageradas, urgencia artificial, solicitud de datos personales o links sospechosos.

### ¿Por qué es relevante diferenciarlos y cómo se aplica la clasificación automática?

Diferenciar spam de ham es crucial porque protege a los usuarios de fraudes y estafas, reduce la sobrecarga de información irrelevante y mejora la experiencia de comunicación digital. Según estudios de ciberseguridad, más del 45% del tráfico global de correos electrónicos corresponde a spam.

La **clasificación automática** aborda este problema mediante técnicas de aprendizaje automático. El enfoque más clásico es el **clasificador Bayesiano Ingenuo (Naive Bayes)**, que estima la probabilidad de que un mensaje sea spam dado el conjunto de palabras que contiene, lo que está directamente relacionado con el módulo de Incertidumbre. El modelo aprende durante el entrenamiento qué palabras son más frecuentes en cada clase y, ante un nuevo mensaje, calcula la probabilidad posterior para clasificarlo.

El preprocesamiento del texto es un paso fundamental antes de cualquier clasificación ya que limpia el ruido y reduce la dimensionalidad del vocabulario, haciendo el modelo más eficiente y preciso.

---

## 2. Carga y Exploración de Datos (EDA)

### Dataset

Se utilizó el archivo `spam_ham.csv`, separado por punto y coma, con codificación `latin-1`. Contiene **5,562 mensajes** SMS etiquetados como *spam* o *ham*.

| Clase | Cantidad | Proporción |
|-------|----------|------------|
| Ham   | 4,815    | 86.6%      |
| Spam  | 746      | 13.4%      |

El dataset presenta un **desbalance de clases** marcado: los mensajes legítimos superan casi 6:1 a los spam.

### 5 Mensajes Aleatorios (muestra)

| # | Etiqueta | Mensaje (extracto) |
|---|----------|--------------------|
| 1 | HAM | "U come n search tat vid..not finishd.." |
| 2 | HAM | "Call me da, i am waiting for your call." |
| 3 | HAM | "As I entered my cabin my PA said, 'Happy B'day Boss!'" |
| 4 | HAM | "Just checked out, heading out to drop off my stuff now" |
| 5 | HAM | "I can't keep going through this. It was never my intention..." |

### Observaciones del EDA

**Distribución de longitud:** Los mensajes spam son notablemente más largos que los ham en promedio (138.7 vs 66.9 caracteres). Los spammers intentan incluir la mayor cantidad de información posible para persuadir al receptor.

**Palabras más frecuentes antes del preprocesamiento:** En los mensajes spam dominan preposiciones, artículos y palabras genéricas como *"to"*, *"a"*, *"for"*, *"you"*, *"your"*, mezcladas con términos como *"free"*, *"call"*, *"text"*. En ham predominan palabras cotidianas como *"I"*, *"to"*, *"and"*, *"the"*, *"u"*.

**Palabras en común (pre-preprocesamiento):** *a, and, for, have, is, the, to, u, you, your* todas son stopwords que no aportan información discriminativa, lo que confirma la necesidad del preprocesamiento.

---

## 3. Preprocesamiento de Texto con NLTK

Se implementaron las siguientes transformaciones usando la biblioteca **NLTK**:

### 3.1 Tokenización
Divide el texto en unidades mínimas (tokens)
**¿Por qué es útil?** Es el primer paso obligatoriO ya que convierte una cadena de caracteres en una lista de elementos procesables individualmente.

```python
tokens = word_tokenize("Free entry in 2 a wkly comp!")
# → ['Free', 'entry', 'in', '2', 'a', 'wkly', 'comp', '!']
```

### 3.2 Conversión a minúsculas
Transforma cada token a su forma en minúsculas.  
**¿Por qué es útil?** Evita que la misma palabra se trate como dos entidades distintas por diferencias en mayúsculas. "FREE", "Free" y "free" deben ser el mismo token.

```python
tokens = [t.lower() for t in tokens]
# → ['free', 'entry', 'in', '2', 'a', 'wkly', 'comp', '!']
```

### 3.3 Eliminación de signos de puntuación y dígitos
Filtra los tokens que son signos de puntuación (`!`, `,`, `.`, etc.) o secuencias numéricas.  
**¿Por qué es útil?** Los signos de puntuación raramente tienen valor semántico para la clasificación. Los números tampoco suelen ser discriminativos (excepto quizás en spam muy específico), y reducirlos limpia el vocabulario.

```python
tokens = [t for t in tokens if t not in string.punctuation and not t.isdigit()]
```

### 3.4 Eliminación de Stopwords
Elimina palabras muy frecuentes del idioma inglés que no aportan significado relevante para la clasificación (artículos, preposiciones, pronombres: *the, a, in, is, you*, etc.).  
**¿Por qué es útil?** Las stopwords representan entre el 30-40% de cualquier texto pero no son discriminativas entre spam y ham. Eliminarlas reduce la dimensionalidad del vocabulario y enfoca el modelo en las palabras realmente informativas.

```python
stop_words = set(stopwords.words('english'))
tokens = [t for t in tokens if t not in stop_words]
```

### 3.5 Stemming (Porter Stemmer)
**¿Qué hace?** Reduce cada palabra a su raíz morfológica recortando sufijos: *"running" → "run"*, *"calling" → "call"*, *"prizes" → "prize"*.  
**¿Por qué stemming y no lemmatización?** Se optó por el **Porter Stemmer** sobre la lemmatización (WordNet) por dos razones prácticas:
1. El stemming no requiere un diccionario lingüístico externo, lo que lo hace más portable y rápido.
2. Para la tarea de clasificación de spam, la precisión morfológica de la lemmatización no aporta una ventaja significativa: lo importante es agrupar variantes de la misma raíz, no obtener la forma canónica exacta del diccionario.

El stemming reduce el vocabulario efectivo (menos parámetros en el modelo) y agrupa términos semánticamente relacionados bajo el mismo token.

```python
stemmer = PorterStemmer()
tokens = [stemmer.stem(t) for t in tokens]
```

**Ejemplo completo de transformación:**

| Etapa | Resultado |
|-------|-----------|
| Original | `"WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!"` |
| Tokenizado | `['WINNER', '!', '!', 'As', 'a', 'valued', 'network', ...]` |
| Minúsculas | `['winner', '!', '!', 'as', 'a', 'valued', 'network', ...]` |
| Sin puntuación/dígitos | `['winner', 'as', 'a', 'valued', 'network', 'customer', ...]` |
| Sin stopwords | `['winner', 'valued', 'network', 'customer', 'selected', ...]` |
| Stemming | `['winner', 'valu', 'network', 'custom', 'select', 'receiv', 'prize', 'reward']` |

---

## 4. Análisis Posterior al Preprocesamiento

### Longitud de mensajes (en tokens)

| Clase | Longitud media (tokens) |
|-------|------------------------|
| Spam  | 12.3                   |
| Ham   | 7.0                    |

La diferencia de longitud se mantiene incluso tras eliminar stopwords y reducir a stems. Esto sugiere que **la longitud del mensaje es una característica discriminativa útil** para la clasificación.

### Palabras más frecuentes post-preprocesamiento

**Top palabras SPAM:** `call`, `free`, `txt`, `ur`, `mobil`, `text`, `stop`, `claim`, `repli`, `prize`, `cash`, `send`, `award`, `servic`, `tone`, `urgent`, `nokia`, `week`, `get`

**Top palabras HAM:** `call`, `get`, `ur`, `ok`, `go`, `come`, `lt`, `know`, `lor`, `good`, `like`, `love`, `home`, `want`, `need`, `one`, `day`, `time`, `sorri`

**Palabras en común (post-preprocesamiento):** `call`, `get`, `ur` — solo 3, a diferencia de 10 en el análisis pre-preprocesamiento. Esto demuestra que el preprocesamiento **aumentó la separabilidad** entre clases.

---

## 5. Reflexión y Análisis

### ¿Qué cambios son más notorios entre los indicadores antes y después del preprocesamiento?

El cambio más evidente es la **reducción drástica del vocabulario compartido** entre spam y ham: antes del preprocesamiento, 10 de las 20 palabras más frecuentes eran comunes a ambas clases (todas stopwords). Después, solo 3 tokens coinciden. Esto significa que el preprocesamiento aumentó significativamente la capacidad discriminativa del vocabulario.

La **longitud de los mensajes en tokens** también se redujo considerablemente (spam: de 138.7 caracteres a 12.3 tokens; ham: de 66.9 a 7.0 tokens), reflejando la eliminación de stopwords y puntuación. La diferencia proporcional entre clases se mantiene, lo que confirma que la longitud es una señal real.

Las **nubes de palabras** (WordCloud) post-preprocesamiento son mucho más limpias e informativas: muestran claramente los términos característicos de cada clase, sin que palabras genéricas como "the" o "and" dominen la visualización.

### Palabras en común vs. exclusivas de cada clase

**Palabras en común** (post-preprocesamiento): `call`, `get`, `ur` — palabras genéricas de conversación que aparecen en ambos contextos.

**Palabras exclusivas de SPAM:** `free`, `txt`, `mobil`, `stop`, `claim`, `repli`, `prize`, `cash`, `send`, `award`, `servic`, `tone`, `urgent`, `nokia`, `week`, `text`, `new`. El vocabulario relacionado con **ofertas comerciales, premios, urgencia y canales de respuesta** (txt, reply, stop).

**Palabras exclusivas de HAM:** `ok`, `go`, `come`, `know`, `lor`, `good`, `like`, `love`, `home`, `want`, `need`, `one`, `day`, `time`, `sorri`. Corresponden a **lenguaje conversacional cotidiano**, afectivo y situacional.

**Patrones deducibles:**
- El spam tiene un vocabulario orientado a la **acción inmediata**: convencer al receptor de que actúe (claim, send, reply, stop).
- El ham tiene vocabulario **relacional y contextual**: expresa relaciones personales, estados y situaciones cotidianas.
- La presencia de términos como *"urgent"*, *"free"*, *"prize"*, *"cash"* son señales altamente indicativas de spam.

### Características útiles para distinguir spam de ham

Basándose en el análisis exploratorio, las siguientes características del texto son candidatas prometedoras para un clasificador:

**Características numéricas (features):**
- **Longitud del mensaje** (en caracteres y en tokens): los mensajes spam son sistemáticamente más largos.
- **Presencia de palabras clave de alta señal**: *free, prize, claim, urgent, cash, winner* — cualquiera de estas eleva drásticamente la probabilidad de spam.
- **Frecuencia relativa de ciertos stems**: los stems *"free", "win", "claim", "cash"* casi no aparecen en ham.
- **Proporción de mayúsculas**: el spam tiende a usar más mayúsculas para llamar la atención (p.ej., "WINNER!!", "FREE ENTRY").
- **Presencia de números de teléfono o códigos**: muchos spam incluyen instrucciones como "call 09..." o "text STOP".
- **Signos de puntuación excesivos**: uso de múltiples `!!` o `?!` es más común en spam.

Estas características podrían alimentar directamente un clasificador Naive Bayes, donde la probabilidad de cada token dado la clase (`P(token | spam)` vs `P(token | ham)`) es el núcleo del modelo de incertidumbre.

---
