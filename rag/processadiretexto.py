import re

def remover_repeticoes(texto: str, max_repeticoes: int = 3) -> str:
    """Remove repetições consecutivas de frases ou palavras."""
    linhas = texto.strip().split("\n")
    resultado = []
    ultimas = []

    for linha in linhas:
        if linha not in ultimas:
            resultado.append(linha)
            ultimas.append(linha)
            if len(ultimas) > max_repeticoes:
                ultimas.pop(0)
    return "\n".join(resultado)

def limpar_espacos(texto: str) -> str:
    """Remove espaços duplicados e limpa espaços em branco extras."""
    texto = re.sub(r'\s+', ' ', texto)  # Substitui múltiplos espaços por 1
    texto = re.sub(r'\s*\n\s*', '\n', texto)  # Remove espaços nas quebras de linha
    return texto.strip()

def formatar_resposta(texto: str) -> str:
    """Aplica toda a limpeza e padronização."""
    texto = remover_repeticoes(texto)
    texto = limpar_espacos(texto)

    # Adicional: garantir que frases sejam separadas em parágrafos curtos
    texto = re.sub(r'(?<=[.?!])\s+(?=[A-Z])', '\n', texto)  # Quebra após pontuação
    return texto.strip()
