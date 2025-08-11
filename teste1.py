import os
import fitz
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Caminho real da sua pasta no Drive
caminho_dados = "C:/Users/Vitor/Documents/TAREA/dados"

# Lista os PDFs do Google Drive
caminhos_pdf = [os.path.join(caminho_dados, nome) for nome in os.listdir(caminho_dados) if nome.endswith(".pdf")]

# Função para extrair texto
def extrair_pdf(caminho):
    texto = ""
    with fitz.open(caminho) as doc:
        for pagina in doc:
            texto += pagina.get_text() + "\n"
    return texto

# Extrair os textos
textos_extraidos = {}

for caminho in caminhos_pdf:
    nome_arquivo = os.path.basename(caminho)
    texto = extrair_pdf(caminho)
    textos_extraidos[nome_arquivo] = texto

# Mostrar início dos textos
for nome, conteudo in textos_extraidos.items():
    print(f"--- {nome} ---")
    print(conteudo[:500])
    print("\n\n")


# Salva o dicionário com os textos extraídos em um arquivo .json
with open("textos_extraidos.json", "w", encoding="utf-8") as f:
    json.dump(textos_extraidos, f, ensure_ascii=False, indent=2)

print("Arquivo 'textos_extraidos.json' salvo com sucesso!")


#rotulando documentos
rotulos_manualmente_definidos = {
    "Lei_9394_20121996.pdf": "lei",
    "Portaria_81_25082015.pdf": "portaria",
    "Resolucao_909_28032022.pdf": "resolução"}

# Uso do NLTK
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
stopwords_portugues = stopwords.words('portuguese')

vetorizador = TfidfVectorizer(stop_words=stopwords_portugues, max_features=1000)

# Leitura de PDFs


# Preparar dados de treino
X_treino = [textos_extraidos[nome] for nome in rotulos_manualmente_definidos]
y_treino = [rotulos_manualmente_definidos[nome] for nome in rotulos_manualmente_definidos]

# Dados para teste (os que não estão rotulados)
X_teste = [textos_extraidos[nome] for nome in textos_extraidos if nome not in rotulos_manualmente_definidos]
nomes_teste = [nome for nome in textos_extraidos if nome not in rotulos_manualmente_definidos]

# Vetorização
vetorizador = TfidfVectorizer(stop_words=stopwords_portugues, max_features=1000)
X_treino_vetorizado = vetorizador.fit_transform(X_treino)
X_teste_vetorizado = vetorizador.transform(X_teste)

# Treinar MultinomialNB
modelo = MultinomialNB()
modelo.fit(X_treino_vetorizado, y_treino)

# Prever
y_pred = modelo.predict(X_teste_vetorizado)

# Mostrar resultado
for nome, pred in zip(nomes_teste, y_pred):
    print(f"{nome}: {pred}")


###############################################################


# Supondo que você já tem seu dicionário textos_extraidos
nomes_arquivos = list(textos_extraidos.keys())
textos = list(textos_extraidos.values())

def buscar_documentos(consulta, textos, nomes, top_n=3):
    corpus = [consulta] + textos
    vetor = TfidfVectorizer()  # removido stop_words='portuguese'
    matriz_tfidf = vetor.fit_transform(corpus)
    similaridades = cosine_similarity(matriz_tfidf[0:1], matriz_tfidf[1:]).flatten()
    indices_mais_relevantes = similaridades.argsort()[::-1][:top_n]

    resultados = []
    for idx in indices_mais_relevantes:
        resultados.append({
            'arquivo': nomes[idx],
            'trecho': textos[idx][:300],
            'similaridade': round(float(similaridades[idx]), 4)
        })

    return resultados

while True:
    consulta = input("\nDigite sua pergunta (ou 'sair' para encerrar): ")
    if consulta.lower() == 'sair':
        break

    resultados = buscar_documentos(consulta, textos, nomes_arquivos)

    print("\n=== RESULTADOS MAIS RELEVANTES ===")
    for resultado in resultados:
        print(f"\n📄 Arquivo: {resultado['arquivo']}")
        print(f"🔎 Similaridade: {resultado['similaridade']}")
        print(f"📚 Trecho:\n{resultado['trecho']}...")