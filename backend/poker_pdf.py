"""PDF da grelha de poker de dados (página /excel), com os nomes e os pontos do jogo."""
from __future__ import annotations

import io

RONDAS = 10
# Os mesmos pontos da tabela «Pontuação» de frontend/excel/index.html (o teste confirma que são iguais).
COMBINACOES = {
    1: "Um par",
    2: "Dois pares",
    3: "Trinca (3 iguais)",
    4: "Sequência pequena (1-2-3-4-5)",
    5: "Sequência grande (2-3-4-5-6)",
    6: "Full House (3+2)",
    7: "Poker (4 iguais)",
    10: "Grande Poker (5 iguais)",
}


def _texto(nome: str) -> str:
    # A letra do PDF só tem caracteres da Europa ocidental; o resto (emojis…) sai como «?».
    return " ".join(nome.split()).encode("cp1252", "replace").decode("cp1252")


def linhas_da_grelha(jogadores: list[tuple[str, list[int]]]) -> list[list[str]]:
    """Linhas com nome, 10 rondas, total e lugar. Empatados ficam no mesmo lugar; com 0 pontos não há lugar."""
    com_dados = [(i, _texto(nome), pontos) for i, (nome, pontos) in enumerate(jogadores, 1) if nome.strip() or any(pontos)]
    if not com_dados:  # grelha por preencher: vai em branco, para imprimir
        com_dados = [(i, "", []) for i in range(1, 9)]
    totais = [sum(pontos) for _, _, pontos in com_dados]
    linhas = []
    for (i, nome, pontos), total in zip(com_dados, totais):
        rondas = [str(p) if p else "" for p in pontos] + [""] * (RONDAS - len(pontos))
        lugar = f"{1 + sum(t > total for t in totais)}.º" if total else ""
        linhas.append([nome or f"Jogador {i}", *rondas, str(total) if total else "", lugar])
    return linhas


def criar_pdf(jogadores: list[tuple[str, list[int]]]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

    azul, claro, linha = colors.HexColor("#3a66b5"), colors.HexColor("#edf2fa"), colors.HexColor("#c3cfe2")
    titulo = "Poker de dados: registo de pontuação"
    base = [
        ("GRID", (0, 0), (-1, -1), 0.5, linha),
        ("BACKGROUND", (0, 0), (-1, 0), azul),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    linhas = linhas_da_grelha(jogadores)
    for l in linhas:  # nomes que não cabem na coluna acabam em «…»
        nome = l[0]
        while stringWidth(l[0], "Helvetica-Bold", 9) > 158:
            nome = nome[:-1]
            l[0] = nome.rstrip() + "…"
    grelha = Table(
        [["Jogador", *(f"Ronda {r}" for r in range(1, RONDAS + 1)), "Total", "Classificação"], *linhas],
        colWidths=[170, *[48] * RONDAS, 42, 74],
        rowHeights=[22] + [26] * len(linhas),
        hAlign="LEFT",
    )
    primeiros = [("BACKGROUND", (-2, i), (-1, i), colors.HexColor("#ffe9a8")) for i, l in enumerate(linhas, 1) if l[-1] == "1.º"]
    grelha.setStyle([
        *base,
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("BACKGROUND", (0, 1), (0, -1), claro),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (-2, 1), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (0, -1), 9),
        *primeiros,
    ])
    pontuacao = Table([["Combinação", "Pontos"], *([nome, str(p)] for p, nome in COMBINACOES.items())], hAlign="LEFT")
    pontuacao.setStyle([*base, ("ALIGN", (1, 0), (1, -1), "CENTER"), ("FONTSIZE", (0, 0), (-1, -1), 9)])
    estilo = ParagraphStyle("titulo", fontName="Helvetica-Bold", fontSize=18, leading=24, textColor=colors.HexColor("#24405f"))

    saida = io.BytesIO()
    SimpleDocTemplate(saida, pagesize=landscape(A4), title=titulo, author="Ouviescrevi",
                      leftMargin=30, rightMargin=30, topMargin=28, bottomMargin=28).build(
        [Paragraph(titulo, estilo), Spacer(1, 8), grelha, Spacer(1, 16), pontuacao])
    return saida.getvalue()
