"""
Laboratorio: Incertidumbre
Análisis Exploratorio y Preprocesamiento de Datos - Spam vs Ham
"""

# =============================================================================
# INSTALACIÓN DE DEPENDENCIAS (ejecutar solo si no están instaladas)
# pip install nltk pandas matplotlib seaborn wordcloud
# =============================================================================

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from wordcloud import WordCloud
import nltk
import string
import warnings
import random
warnings.filterwarnings('ignore')

# Descargar recursos NLTK necesarios
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from collections import Counter

# Paleta de colores consistente
COLOR_HAM  = '#2196F3'   # azul
COLOR_SPAM = '#F44336'   # rojo

# =============================================================================
# 1. CARGA DE DATOS
# =============================================================================
print("=" * 65)
print("1. CARGA DEL DATASET")
print("=" * 65)

df = pd.read_csv('spam_ham.csv', encoding='latin-1', sep=';')
df.columns = ['label', 'text']
df.dropna(subset=['text'], inplace=True)
df['text'] = df['text'].astype(str)

print(f"Dataset cargado: {df.shape[0]} mensajes, {df.shape[1]} columnas")
print(f"Columnas: {df.columns.tolist()}")
print(f"\nPrimeras 5 filas:\n{df.head()}")

# =============================================================================
# 2. ANÁLISIS EXPLORATORIO (EDA) - ANTES DEL PREPROCESAMIENTO
# =============================================================================
print("\n" + "=" * 65)
print("2. EDA - ANTES DEL PREPROCESAMIENTO")
print("=" * 65)

# 5 mensajes aleatorios
print("\n--- 5 MENSAJES ALEATORIOS ---")
random.seed(42)
sample_idx = random.sample(range(len(df)), 5)
for i, idx in enumerate(sample_idx, 1):
    row = df.iloc[idx]
    print(f"\n[{i}] Etiqueta: {row['label'].upper()}")
    print(f"    Texto: {row['text'][:120]}{'...' if len(row['text']) > 120 else ''}")

# Cantidad total
total = len(df)
spam_count = (df['label'] == 'spam').sum()
ham_count  = (df['label'] == 'ham').sum()
print(f"\n--- CANTIDAD TOTAL DE MENSAJES ---")
print(f"  Total : {total}")
print(f"  Ham   : {ham_count}  ({ham_count/total*100:.1f}%)")
print(f"  Spam  : {spam_count}  ({spam_count/total*100:.1f}%)")

# Longitud de mensajes
df['length'] = df['text'].apply(len)

# ── Figura 1: Distribución y densidades ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('EDA ANTES DEL PREPROCESAMIENTO', fontsize=14, fontweight='bold')

# Distribución spam vs ham
axes[0].bar(['Ham', 'Spam'], [ham_count, spam_count],
            color=[COLOR_HAM, COLOR_SPAM], edgecolor='white', width=0.5)
axes[0].set_title('Distribución de Clases')
axes[0].set_ylabel('Cantidad de mensajes')
for bar, val in zip(axes[0].patches, [ham_count, spam_count]):
    axes[0].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 20, str(val), ha='center', fontweight='bold')

# Densidad longitud spam
spam_len = df[df['label'] == 'spam']['length']
axes[1].hist(spam_len, bins=40, color=COLOR_SPAM, alpha=0.7, edgecolor='white', density=True)
axes[1].set_title('Densidad Longitud – SPAM')
axes[1].set_xlabel('Longitud del mensaje')
axes[1].set_ylabel('Densidad')

# Densidad longitud ham
ham_len = df[df['label'] == 'ham']['length']
axes[2].hist(ham_len, bins=40, color=COLOR_HAM, alpha=0.7, edgecolor='white', density=True)
axes[2].set_title('Densidad Longitud – HAM')
axes[2].set_xlabel('Longitud del mensaje')
axes[2].set_ylabel('Densidad')

plt.tight_layout()
plt.savefig('eda_01_distribucion_densidad.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n[Figura guardada] eda_01_distribucion_densidad.png")

# ── Top 20 palabras ────────────────────────────────────────────────────────────
def get_top_words(texts, n=20):
    all_words = ' '.join(texts).lower().split()
    return Counter(all_words).most_common(n)

spam_words = get_top_words(df[df['label']=='spam']['text'])
ham_words  = get_top_words(df[df['label']=='ham']['text'])

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('TOP 20 PALABRAS MÁS FRECUENTES (antes del preprocesamiento)',
             fontsize=13, fontweight='bold')

words_s, counts_s = zip(*spam_words)
axes[0].barh(words_s[::-1], counts_s[::-1], color=COLOR_SPAM, alpha=0.85)
axes[0].set_title('SPAM – Top 20 palabras')
axes[0].set_xlabel('Frecuencia')

words_h, counts_h = zip(*ham_words)
axes[1].barh(words_h[::-1], counts_h[::-1], color=COLOR_HAM, alpha=0.85)
axes[1].set_title('HAM – Top 20 palabras')
axes[1].set_xlabel('Frecuencia')

plt.tight_layout()
plt.savefig('eda_02_top20_palabras.png', dpi=150, bbox_inches='tight')
plt.show()
print("[Figura guardada] eda_02_top20_palabras.png")

# ── WordClouds ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('WORDCLOUD – ANTES DEL PREPROCESAMIENTO', fontsize=13, fontweight='bold')

for ax, label, color, title in [
    (axes[0], 'spam', COLOR_SPAM, 'SPAM'),
    (axes[1], 'ham',  COLOR_HAM,  'HAM')
]:
    corpus = ' '.join(df[df['label']==label]['text'])
    wc = WordCloud(width=700, height=400, background_color='white',
                   colormap='Reds' if color==COLOR_SPAM else 'Blues',
                   max_words=100).generate(corpus)
    ax.imshow(wc, interpolation='bilinear')
    ax.set_title(f'WordCloud – {title}', fontsize=12)
    ax.axis('off')

plt.tight_layout()
plt.savefig('eda_03_wordclouds.png', dpi=150, bbox_inches='tight')
plt.show()
print("[Figura guardada] eda_03_wordclouds.png")

# =============================================================================
# 3. PREPROCESAMIENTO
# =============================================================================
print("\n" + "=" * 65)
print("3. PREPROCESAMIENTO DE TEXTO")
print("=" * 65)

stop_words  = set(stopwords.words('english'))
stemmer     = PorterStemmer()

def preprocess(text):
    # 1. Tokenización
    tokens = word_tokenize(text)
    # 2. Minúsculas
    tokens = [t.lower() for t in tokens]
    # 3. Eliminar puntuación y dígitos
    tokens = [t for t in tokens if t not in string.punctuation and not t.isdigit()]
    # 4. Eliminar stopwords
    tokens = [t for t in tokens if t not in stop_words]
    # 5. Stemming (Porter Stemmer)
    tokens = [stemmer.stem(t) for t in tokens]
    # Solo tokens alfabéticos con longitud > 1
    tokens = [t for t in tokens if t.isalpha() and len(t) > 1]
    return tokens

print("Aplicando preprocesamiento... (puede tardar ~30 segundos)")
df['tokens'] = df['text'].apply(preprocess)
df['clean_text'] = df['tokens'].apply(lambda x: ' '.join(x))
df['clean_length'] = df['tokens'].apply(len)
print("Preprocesamiento completado.")

# Ejemplo
print("\n--- EJEMPLO DE PREPROCESAMIENTO ---")
idx_ex = df[df['label']=='spam'].index[2]
print(f"Original : {df.loc[idx_ex, 'text'][:100]}")
print(f"Procesado: {df.loc[idx_ex, 'clean_text'][:100]}")

# =============================================================================
# 4. EDA POSTERIOR AL PREPROCESAMIENTO
# =============================================================================
print("\n" + "=" * 65)
print("4. EDA - DESPUÉS DEL PREPROCESAMIENTO")
print("=" * 65)

spam_clean = df[df['label']=='spam']['clean_length']
ham_clean  = df[df['label']=='ham']['clean_length']

print(f"Longitud media tokens SPAM : {spam_clean.mean():.1f}")
print(f"Longitud media tokens HAM  : {ham_clean.mean():.1f}")

# ── Figura 4: Densidades post-preprocesamiento ──────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('EDA DESPUÉS DEL PREPROCESAMIENTO', fontsize=14, fontweight='bold')

axes[0].bar(['Ham', 'Spam'], [ham_count, spam_count],
            color=[COLOR_HAM, COLOR_SPAM], edgecolor='white', width=0.5)
axes[0].set_title('Distribución de Clases')
axes[0].set_ylabel('Cantidad de mensajes')
for bar, val in zip(axes[0].patches, [ham_count, spam_count]):
    axes[0].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 20, str(val), ha='center', fontweight='bold')

axes[1].hist(spam_clean, bins=40, color=COLOR_SPAM, alpha=0.7, edgecolor='white', density=True)
axes[1].set_title('Densidad Longitud – SPAM (tokens)')
axes[1].set_xlabel('Número de tokens')
axes[1].set_ylabel('Densidad')

axes[2].hist(ham_clean, bins=40, color=COLOR_HAM, alpha=0.7, edgecolor='white', density=True)
axes[2].set_title('Densidad Longitud – HAM (tokens)')
axes[2].set_xlabel('Número de tokens')
axes[2].set_ylabel('Densidad')

plt.tight_layout()
plt.savefig('post_01_distribucion_densidad.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n[Figura guardada] post_01_distribucion_densidad.png")

# ── Top 20 post-preprocesamiento ────────────────────────────────────────────
def get_top_tokens(token_series, n=20):
    all_tokens = [t for tokens in token_series for t in tokens]
    return Counter(all_tokens).most_common(n)

spam_top_post = get_top_tokens(df[df['label']=='spam']['tokens'])
ham_top_post  = get_top_tokens(df[df['label']=='ham']['tokens'])

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('TOP 20 PALABRAS MÁS FRECUENTES (después del preprocesamiento)',
             fontsize=13, fontweight='bold')

words_s, counts_s = zip(*spam_top_post)
axes[0].barh(words_s[::-1], counts_s[::-1], color=COLOR_SPAM, alpha=0.85)
axes[0].set_title('SPAM – Top 20 tokens')
axes[0].set_xlabel('Frecuencia')

words_h, counts_h = zip(*ham_top_post)
axes[1].barh(words_h[::-1], counts_h[::-1], color=COLOR_HAM, alpha=0.85)
axes[1].set_title('HAM – Top 20 tokens')
axes[1].set_xlabel('Frecuencia')

plt.tight_layout()
plt.savefig('post_02_top20_tokens.png', dpi=150, bbox_inches='tight')
plt.show()
print("[Figura guardada] post_02_top20_tokens.png")

# ── WordClouds post ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('WORDCLOUD – DESPUÉS DEL PREPROCESAMIENTO', fontsize=13, fontweight='bold')

for ax, label, color, title in [
    (axes[0], 'spam', COLOR_SPAM, 'SPAM'),
    (axes[1], 'ham',  COLOR_HAM,  'HAM')
]:
    corpus = ' '.join(df[df['label']==label]['clean_text'])
    wc = WordCloud(width=700, height=400, background_color='white',
                   colormap='Reds' if color==COLOR_SPAM else 'Blues',
                   max_words=100).generate(corpus)
    ax.imshow(wc, interpolation='bilinear')
    ax.set_title(f'WordCloud – {title} (limpio)', fontsize=12)
    ax.axis('off')

plt.tight_layout()
plt.savefig('post_03_wordclouds.png', dpi=150, bbox_inches='tight')
plt.show()
print("[Figura guardada] post_03_wordclouds.png")

# =============================================================================
# 5. ANÁLISIS COMPARATIVO
# =============================================================================
print("\n" + "=" * 65)
print("5. ANÁLISIS COMPARATIVO")
print("=" * 65)

spam_set_pre  = set(w for w,_ in spam_words)
ham_set_pre   = set(w for w,_ in ham_words)
spam_set_post = set(w for w,_ in spam_top_post)
ham_set_post  = set(w for w,_ in ham_top_post)

comunes_pre  = spam_set_pre  & ham_set_pre
comunes_post = spam_set_post & ham_set_post
excl_spam    = spam_set_post - ham_set_post
excl_ham     = ham_set_post  - spam_set_post

print(f"\nPalabras en común (pre-preprocesamiento) : {sorted(comunes_pre)}")
print(f"Palabras en común (post-preprocesamiento): {sorted(comunes_post)}")
print(f"\nExclusivas SPAM (top 20 post): {sorted(excl_spam)}")
print(f"Exclusivas HAM  (top 20 post): {sorted(excl_ham)}")

print(f"\nLongitud promedio ANTES (chars) - SPAM: {df[df['label']=='spam']['length'].mean():.1f} | HAM: {df[df['label']=='ham']['length'].mean():.1f}")
print(f"Longitud promedio DESPUÉS (tokens) - SPAM: {spam_clean.mean():.1f} | HAM: {ham_clean.mean():.1f}")

print("\n" + "=" * 65)
print("Script finalizado. Revisa las 6 imágenes generadas.")
print("=" * 65)
