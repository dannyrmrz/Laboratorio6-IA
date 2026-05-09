"""
=============================================================================
  PROYECTO #3 - CC3085 Inteligencia Artificial
  Clasificador SPAM / HAM con Naive Bayes
  Autor: [Tu nombre]
=============================================================================

Dependencias:
    pip install nltk pandas matplotlib seaborn wordcloud scikit-learn

Archivos requeridos (en la misma carpeta):
    - spam_ham.csv          (dataset de entrenamiento/evaluacion)
    - spam-testset.csv      (test set para prediccion por ID)
"""

# =============================================================================
# IMPORTS
# =============================================================================
import os, sys, math, string, random, warnings
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, classification_report,
                             precision_score, recall_score, f1_score)
import numpy as np

warnings.filterwarnings('ignore')

# Descargar recursos NLTK
for r in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']:
    nltk.download(r, quiet=True)

# =============================================================================
# CONFIGURACION GLOBAL
# =============================================================================
TRAIN_CSV   = 'spam_ham.csv'
TEST_CSV    = 'spam-testset.csv'
ENCODING    = 'latin-1'
SEP         = ';'
COLOR_HAM   = '#2196F3'
COLOR_SPAM  = '#F44336'
ALPHA       = 5.0        # Suavizado de Lidstone
THRESHOLD   = 0.5        # Umbral de clasificacion
EXPLAIN_TOP = 3          # Top palabras a mostrar en prediccion

# =============================================================================
# PREPROCESAMIENTO
# =============================================================================
stop_words = set(stopwords.words('english'))
stemmer    = PorterStemmer()

def preprocess(text):
    """Pipeline completo: tokenizar -> minusculas -> sin puntuacion ->
       sin stopwords -> stemming -> solo alfa len>1."""
    tokens = word_tokenize(str(text))
    tokens = [t.lower() for t in tokens]
    tokens = [t for t in tokens if t not in string.punctuation and not t.isdigit()]
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [stemmer.stem(t) for t in tokens]
    tokens = [t for t in tokens if t.isalpha() and len(t) > 1]
    return tokens

# =============================================================================
# MODELO NAIVE BAYES (desde cero, usando formulas del proyecto)
# =============================================================================
def train_model(token_lists, labels):
    """Entrena Naive Bayes multinomial con suavizado de Lidstone."""
    spam_counts = Counter()
    ham_counts  = Counter()
    spam_docs = ham_docs = 0

    for tokens, label in zip(token_lists, labels):
        if label == 'spam':
            spam_docs += 1
            spam_counts.update(tokens)
        elif label == 'ham':
            ham_docs += 1
            ham_counts.update(tokens)

    total = spam_docs + ham_docs
    vocab = set(spam_counts) | set(ham_counts)

    return {
        'spam_counts': spam_counts,
        'ham_counts':  ham_counts,
        'spam_total':  sum(spam_counts.values()),
        'ham_total':   sum(ham_counts.values()),
        'vocab_size':  len(vocab),
        'spam_prior':  spam_docs / total,
        'ham_prior':   ham_docs  / total,
    }

def predict_proba(tokens, m, alpha=ALPHA):
    """
    Calcula P(SPAM|W1..Wn) usando Naive Bayes con suavizado Lidstone.
    Formula del proyecto: p = p1*p2*...*pn / (p1*p2*...*pn + (1-p1)*(1-p2)*...*(1-pn))
    Implementado en log-space para evitar underflow numerico.
    """
    V = m['vocab_size']

    if not tokens:
        total = m['spam_prior'] + m['ham_prior']
        return {'spam': m['spam_prior'] / total, 'ham': m['ham_prior'] / total}

    log_spam = math.log(m['spam_prior'])
    log_ham  = math.log(m['ham_prior'])

    for tok in tokens:
        p_w_spam = (m['spam_counts'][tok] + alpha) / (m['spam_total'] + alpha * V)
        p_w_ham  = (m['ham_counts'][tok]  + alpha) / (m['ham_total']  + alpha * V)
        log_spam += math.log(p_w_spam)
        log_ham  += math.log(p_w_ham)

    # Normalizacion numerica (evita overflow en exp)
    mx = max(log_spam, log_ham)
    se = math.exp(log_spam - mx)
    he = math.exp(log_ham  - mx)
    t  = se + he
    return {'spam': se / t, 'ham': he / t}

def get_top_predictors(tokens, m, n=EXPLAIN_TOP, alpha=ALPHA):
    """Devuelve los N tokens con mayor poder predictivo para spam."""
    counter = Counter(tokens)
    V = m['vocab_size']
    contribs = []

    for tok, cnt in counter.items():
        p_w_spam = (m['spam_counts'][tok] + alpha) / (m['spam_total'] + alpha * V)
        p_w_ham  = (m['ham_counts'][tok]  + alpha) / (m['ham_total']  + alpha * V)
        # Score positivo = apunta a spam, negativo = apunta a ham
        score = (math.log(p_w_spam) - math.log(p_w_ham)) * cnt
        contribs.append((tok, score, p_w_spam / p_w_ham))

    # Ordenar por score descendente (mayor contribucion a spam primero)
    return sorted(contribs, key=lambda x: x[1], reverse=True)[:n]

# =============================================================================
# HELPERS DE VISUALIZACION
# =============================================================================
def get_top_words_raw(texts, n=20):
    all_words = ' '.join(texts).lower().split()
    return Counter(all_words).most_common(n)

def get_top_tokens(token_series, n=20):
    all_tokens = [t for tokens in token_series for t in tokens]
    return Counter(all_tokens).most_common(n)

def plot_top20(spam_wf, ham_wf, title, fname):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(title, fontsize=13, fontweight='bold')

    words_s, counts_s = zip(*spam_wf)
    axes[0].barh(words_s[::-1], counts_s[::-1], color=COLOR_SPAM, alpha=0.85)
    axes[0].set_title('SPAM – Top 20')
    axes[0].set_xlabel('Frecuencia')

    words_h, counts_h = zip(*ham_wf)
    axes[1].barh(words_h[::-1], counts_h[::-1], color=COLOR_HAM, alpha=0.85)
    axes[1].set_title('HAM – Top 20')
    axes[1].set_xlabel('Frecuencia')

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"[Figura guardada] {fname}")

def plot_wordclouds(df, text_col, title, fname):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(title, fontsize=13, fontweight='bold')
    for ax, label, cmap, ttl in [
        (axes[0], 'spam', 'Reds', 'SPAM'),
        (axes[1], 'ham',  'Blues', 'HAM')
    ]:
        corpus = ' '.join(df[df['label'] == label][text_col])
        wc = WordCloud(width=700, height=400, background_color='white',
                       colormap=cmap, max_words=100).generate(corpus)
        ax.imshow(wc, interpolation='bilinear')
        ax.set_title(f'WordCloud – {ttl}', fontsize=12)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"[Figura guardada] {fname}")

# =============================================================================
# FUNCIONES DE CADA SECCION DEL MENU
# =============================================================================

# ── A) EDA ────────────────────────────────────────────────────────────────────
def menu_eda(df):
    print("\n" + "="*65)
    print("  EDA – ANÁLISIS EXPLORATORIO INICIAL")
    print("="*65)

    total      = len(df)
    spam_count = (df['label'] == 'spam').sum()
    ham_count  = (df['label'] == 'ham').sum()

    print(f"\n  Total de mensajes : {total}")
    print(f"  HAM               : {ham_count}  ({ham_count/total*100:.1f}%)")
    print(f"  SPAM              : {spam_count}  ({spam_count/total*100:.1f}%)")

    print("\n  --- 5 MENSAJES ALEATORIOS ---")
    sample = df.sample(5, random_state=42)
    for i, (_, row) in enumerate(sample.iterrows(), 1):
        print(f"\n  [{i}] [{row['label'].upper()}] {row['text'][:110]}{'...' if len(row['text'])>110 else ''}")

    # Figura 1: distribucion + densidades
    df['length'] = df['text'].apply(len)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('EDA – ANTES DEL PREPROCESAMIENTO', fontsize=14, fontweight='bold')

    axes[0].bar(['Ham', 'Spam'], [ham_count, spam_count],
                color=[COLOR_HAM, COLOR_SPAM], edgecolor='white', width=0.5)
    axes[0].set_title('Distribución de Clases')
    axes[0].set_ylabel('Cantidad de mensajes')
    for bar, val in zip(axes[0].patches, [ham_count, spam_count]):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 20, str(val), ha='center', fontweight='bold')

    axes[1].hist(df[df['label']=='spam']['length'], bins=40,
                 color=COLOR_SPAM, alpha=0.7, edgecolor='white', density=True)
    axes[1].set_title('Densidad Longitud – SPAM'); axes[1].set_xlabel('Caracteres'); axes[1].set_ylabel('Densidad')

    axes[2].hist(df[df['label']=='ham']['length'], bins=40,
                 color=COLOR_HAM, alpha=0.7, edgecolor='white', density=True)
    axes[2].set_title('Densidad Longitud – HAM'); axes[2].set_xlabel('Caracteres'); axes[2].set_ylabel('Densidad')

    plt.tight_layout()
    plt.savefig('eda_01_distribucion_densidad.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n[Figura guardada] eda_01_distribucion_densidad.png")

    # Top 20 palabras sin preprocesar
    spam_wf = get_top_words_raw(df[df['label']=='spam']['text'])
    ham_wf  = get_top_words_raw(df[df['label']=='ham']['text'])
    plot_top20(spam_wf, ham_wf,
               'TOP 20 PALABRAS (antes del preprocesamiento)',
               'eda_02_top20_palabras.png')

    # WordClouds
    plot_wordclouds(df, 'text',
                    'WORDCLOUD – ANTES DEL PREPROCESAMIENTO',
                    'eda_03_wordclouds.png')

    # Palabras en comun
    comunes = set(w for w,_ in spam_wf) & set(w for w,_ in ham_wf)
    print(f"\n  Palabras en comun (pre-preprocesamiento): {sorted(comunes)}")

# ── B) Preprocesamiento + EDA posterior ──────────────────────────────────────
def menu_preprocesamiento(df):
    print("\n" + "="*65)
    print("  PREPROCESAMIENTO + EDA POSTERIOR")
    print("="*65)
    print("  Aplicando pipeline NLTK (puede tardar ~30 segundos)...")

    df['tokens']       = df['text'].apply(preprocess)
    df['clean_text']   = df['tokens'].apply(' '.join)
    df['clean_length'] = df['tokens'].apply(len)

    # Ejemplo
    ex = df[df['label']=='spam'].iloc[2]
    print(f"\n  Ejemplo de transformacion:")
    print(f"  Original  : {ex['text'][:90]}")
    print(f"  Procesado : {ex['clean_text'][:90]}")

    spam_cl = df[df['label']=='spam']['clean_length']
    ham_cl  = df[df['label']=='ham']['clean_length']
    print(f"\n  Longitud media tokens  SPAM: {spam_cl.mean():.1f}  |  HAM: {ham_cl.mean():.1f}")

    # Densidades post
    ham_count  = (df['label']=='ham').sum()
    spam_count = (df['label']=='spam').sum()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('EDA – DESPUÉS DEL PREPROCESAMIENTO', fontsize=14, fontweight='bold')

    axes[0].bar(['Ham', 'Spam'], [ham_count, spam_count],
                color=[COLOR_HAM, COLOR_SPAM], edgecolor='white', width=0.5)
    axes[0].set_title('Distribución de Clases')
    axes[0].set_ylabel('Cantidad de mensajes')
    for bar, val in zip(axes[0].patches, [ham_count, spam_count]):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 20, str(val), ha='center', fontweight='bold')

    axes[1].hist(spam_cl, bins=40, color=COLOR_SPAM, alpha=0.7, edgecolor='white', density=True)
    axes[1].set_title('Densidad Longitud – SPAM (tokens)'); axes[1].set_xlabel('Tokens'); axes[1].set_ylabel('Densidad')

    axes[2].hist(ham_cl, bins=40, color=COLOR_HAM, alpha=0.7, edgecolor='white', density=True)
    axes[2].set_title('Densidad Longitud – HAM (tokens)'); axes[2].set_xlabel('Tokens'); axes[2].set_ylabel('Densidad')

    plt.tight_layout()
    plt.savefig('post_01_distribucion_densidad.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n[Figura guardada] post_01_distribucion_densidad.png")

    spam_top = get_top_tokens(df[df['label']=='spam']['tokens'])
    ham_top  = get_top_tokens(df[df['label']=='ham']['tokens'])
    plot_top20(spam_top, ham_top,
               'TOP 20 TOKENS (después del preprocesamiento)',
               'post_02_top20_tokens.png')
    plot_wordclouds(df, 'clean_text',
                    'WORDCLOUD – DESPUÉS DEL PREPROCESAMIENTO',
                    'post_03_wordclouds.png')

    comunes = set(w for w,_ in spam_top) & set(w for w,_ in ham_top)
    excl_spam = set(w for w,_ in spam_top) - set(w for w,_ in ham_top)
    excl_ham  = set(w for w,_ in ham_top)  - set(w for w,_ in spam_top)
    print(f"\n  Palabras en comun (post): {sorted(comunes)}")
    print(f"  Exclusivas SPAM: {sorted(excl_spam)}")
    print(f"  Exclusivas HAM : {sorted(excl_ham)}")

    return df  # devuelve df con columnas de tokens

# ── C) Metricas de rendimiento ────────────────────────────────────────────────
def menu_metricas(df):
    print("\n" + "="*65)
    print("  PRUEBAS DE RENDIMIENTO – MATRIZ DE CONFUSION Y METRICAS")
    print("="*65)

    # Preprocesar si no se hizo aun
    if 'tokens' not in df.columns:
        print("  Preprocesando datos (puede tardar ~30 segundos)...")
        df['tokens'] = df['text'].apply(preprocess)

    # Split 80/20
    X = df['tokens'].tolist()
    y = df['label'].tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"\n  Train: {len(X_train)} mensajes  |  Test: {len(X_test)} mensajes")

    # Entrenar
    model = train_model(X_train, y_train)

    # Explorar distintos thresholds
    print("\n  Explorando thresholds de clasificacion:")
    print(f"  {'Threshold':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Acc':>8}")
    print("  " + "-"*46)

    best_f1, best_th = -1, 0.5
    for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
        preds = ['spam' if predict_proba(tok, model)['spam'] >= th else 'ham'
                 for tok in X_test]
        prec = precision_score(y_test, preds, pos_label='spam', zero_division=0)
        rec  = recall_score(y_test, preds, pos_label='spam', zero_division=0)
        f1   = f1_score(y_test, preds, pos_label='spam', zero_division=0)
        acc  = sum(p == t for p, t in zip(preds, y_test)) / len(y_test)
        mark = " <-- MEJOR F1" if f1 > best_f1 else ""
        if f1 > best_f1:
            best_f1, best_th = f1, th
        print(f"  {th:>10.1f} {prec:>10.3f} {rec:>8.3f} {f1:>8.3f} {acc:>8.3f}{mark}")

    # Usar el mejor threshold
    print(f"\n  Usando threshold optimo: {best_th}")
    preds_best = ['spam' if predict_proba(tok, model)['spam'] >= best_th else 'ham'
                  for tok in X_test]

    # Matriz de confusion
    cm = confusion_matrix(y_test, preds_best, labels=['spam', 'ham'])
    print(f"\n  Matriz de Confusion (rows=real, cols=predicho):")
    print(f"              pred:SPAM  pred:HAM")
    print(f"  real:SPAM   {cm[0,0]:>8}  {cm[0,1]:>8}")
    print(f"  real:HAM    {cm[1,0]:>8}  {cm[1,1]:>8}")

    # Visualizacion
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdBu_r',
                xticklabels=['SPAM', 'HAM'], yticklabels=['SPAM', 'HAM'],
                ax=ax, linewidths=0.5)
    ax.set_xlabel('Predicho'); ax.set_ylabel('Real')
    ax.set_title(f'Matriz de Confusión (threshold={best_th})', fontweight='bold')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[Figura guardada] confusion_matrix.png")

    # Reporte completo
    print(f"\n  Reporte de Clasificacion (threshold={best_th}):")
    print(classification_report(y_test, preds_best, target_names=['spam', 'ham']))

    # Curva F1 vs threshold (visual)
    ths = np.arange(0.1, 1.0, 0.02)
    f1s, precs, recs = [], [], []
    for th in ths:
        p = ['spam' if predict_proba(tok, model)['spam'] >= th else 'ham' for tok in X_test]
        f1s.append(f1_score(y_test, p, pos_label='spam', zero_division=0))
        precs.append(precision_score(y_test, p, pos_label='spam', zero_division=0))
        recs.append(recall_score(y_test, p, pos_label='spam', zero_division=0))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ths, f1s,   label='F1-Score',  color='purple', lw=2)
    ax.plot(ths, precs, label='Precision', color=COLOR_SPAM, lw=2, linestyle='--')
    ax.plot(ths, recs,  label='Recall',    color=COLOR_HAM,  lw=2, linestyle=':')
    ax.axvline(best_th, color='gray', linestyle='--', alpha=0.7, label=f'Best threshold={best_th}')
    ax.set_xlabel('Threshold'); ax.set_ylabel('Score')
    ax.set_title('Precision / Recall / F1 vs Threshold', fontweight='bold')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('metricas_threshold.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[Figura guardada] metricas_threshold.png")

# ── D) Prediccion por ID del test set ────────────────────────────────────────
def menu_prediccion_id(df):
    print("\n" + "="*65)
    print("  PREDICCION POR ID (test set)")
    print("="*65)

    if not os.path.exists(TEST_CSV):
        print(f"  [ERROR] No se encontro {TEST_CSV}")
        return

    # Preprocesar y entrenar con datos completos
    print("  Preprocesando y entrenando con dataset completo...")
    df_temp = df.copy()
    if 'tokens' not in df_temp.columns:
        df_temp['tokens'] = df_temp['text'].apply(preprocess)
    model = train_model(df_temp['tokens'].tolist(), df_temp['label'].tolist())

    # Cargar test set
    df_test = pd.read_csv(TEST_CSV, encoding=ENCODING, sep=SEP)
    df_test.dropna(subset=['text'], inplace=True)
    df_test['text'] = df_test['text'].astype(str)
    test_map = {str(int(row['id'])): row['text'] for _, row in df_test.iterrows()}
    ids_disp = sorted(test_map.keys(), key=lambda x: int(x))

    print(f"\n  Test set cargado: {len(df_test)} mensajes")
    print(f"  IDs disponibles : {', '.join(ids_disp)}")
    print(f"\n  Ingresa un ID para clasificar (Enter en blanco para volver al menu).")
    print("  " + "-"*60)

    while True:
        raw_id = input("\n  ID: ").strip()
        if raw_id == '':
            break

        text = test_map.get(raw_id)
        if text is None:
            print(f"  ID '{raw_id}' no encontrado.")
            continue

        tokens = preprocess(text)
        probs  = predict_proba(tokens, model)
        pred   = 'SPAM' if probs['spam'] >= THRESHOLD else 'HAM'
        color  = '\033[91m' if pred == 'SPAM' else '\033[94m'
        reset  = '\033[0m'

        print(f"\n  Texto    : {text[:110]}{'...' if len(text)>110 else ''}")
        print(f"  Resultado: {color}{pred}{reset}  |  SPAM {probs['spam']*100:.1f}%  |  HAM {probs['ham']*100:.1f}%")

        top = get_top_predictors(tokens, model, n=3)
        if top:
            print(f"  Top 3 palabras predictivas (mayor P(spam)):")
            for tok, score, ratio in top:
                direccion = "-> SPAM" if score > 0 else "-> HAM"
                print(f"    '{tok}'  P(spam)/P(ham) ratio = {ratio:.2f}  {direccion}")
        else:
            print("  (Sin tokens relevantes tras el preprocesamiento)")

# ── E) Clasificar texto libre ──────────────────────────────────────────────────
def menu_clasificar_texto(df):
    print("\n" + "="*65)
    print("  CLASIFICAR TEXTO LIBRE")
    print("="*65)

    print("  Entrenando modelo (puede tardar ~30 segundos)...")
    df_temp = df.copy()
    if 'tokens' not in df_temp.columns:
        df_temp['tokens'] = df_temp['text'].apply(preprocess)
    model = train_model(df_temp['tokens'].tolist(), df_temp['label'].tolist())

    print("  Modelo listo. Ingresa un mensaje para clasificar (Enter en blanco para volver).")
    print("  " + "-"*60)

    while True:
        texto = input("\n  Mensaje: ").strip()
        if texto == '':
            break

        tokens = preprocess(texto)
        probs  = predict_proba(tokens, model)
        pred   = 'SPAM' if probs['spam'] >= THRESHOLD else 'HAM'
        color  = '\033[91m' if pred == 'SPAM' else '\033[94m'
        reset  = '\033[0m'

        print(f"  Resultado: {color}{pred}{reset}  |  SPAM {probs['spam']*100:.1f}%  |  HAM {probs['ham']*100:.1f}%")

        top = get_top_predictors(tokens, model, n=3)
        if top:
            print(f"  Top 3 palabras con mayor poder predictivo de SPAM:")
            for tok, score, ratio in top:
                direccion = "-> SPAM" if score > 0 else "-> HAM"
                print(f"    '{tok}'  ratio P(spam)/P(ham) = {ratio:.2f}  {direccion}")
        else:
            print("  (Mensaje muy corto o sin tokens relevantes)")

# =============================================================================
# CARGA DEL DATASET PRINCIPAL
# =============================================================================
def cargar_dataset():
    if not os.path.exists(TRAIN_CSV):
        print(f"[ERROR] No se encontro el archivo '{TRAIN_CSV}'.")
        print("  Asegurate de que el CSV este en la misma carpeta que este script.")
        sys.exit(1)

    df = pd.read_csv(TRAIN_CSV, encoding=ENCODING, sep=SEP)
    df.columns = [c.strip().lower() for c in df.columns]

    # El CSV puede tener columnas 'label'+'sms_text' o 'label'+'text'
    if 'sms_text' in df.columns:
        df.rename(columns={'sms_text': 'text'}, inplace=True)

    df.dropna(subset=['text'], inplace=True)
    df['text']  = df['text'].astype(str)
    df['label'] = df['label'].str.strip().str.lower()
    df = df[df['label'].isin(['spam', 'ham'])].reset_index(drop=True)
    return df

# =============================================================================
# MENU PRINCIPAL
# =============================================================================
def main():
    print("\n" + "="*65)
    print("  CC3085 – Clasificador SPAM / HAM | Naive Bayes desde cero")
    print("="*65)
    print("  Cargando dataset...")
    df = cargar_dataset()
    total = len(df)
    n_spam = (df['label']=='spam').sum()
    n_ham  = (df['label']=='ham').sum()
    print(f"  Dataset: {total} mensajes  (HAM={n_ham}, SPAM={n_spam})")

    opciones = {
        '1': ('EDA – Analisis exploratorio inicial',          lambda: menu_eda(df)),
        '2': ('Preprocesamiento + EDA posterior',             lambda: menu_preprocesamiento(df)),
        '3': ('Pruebas de rendimiento (metricas + confusion)', lambda: menu_metricas(df)),
        '4': ('Prediccion por ID del test set',               lambda: menu_prediccion_id(df)),
        '5': ('Clasificar texto libre',                       lambda: menu_clasificar_texto(df)),
        '0': ('Salir',                                        None),
    }

    while True:
        print("\n" + "─"*65)
        print("  MENU PRINCIPAL")
        print("─"*65)
        for k, (desc, _) in opciones.items():
            print(f"  [{k}] {desc}")
        print("─"*65)

        opcion = input("  Selecciona una opcion: ").strip()

        if opcion not in opciones:
            print("  Opcion invalida. Intenta de nuevo.")
            continue

        if opcion == '0':
            print("  Hasta luego.")
            break

        opciones[opcion][1]()

if __name__ == '__main__':
    main()
