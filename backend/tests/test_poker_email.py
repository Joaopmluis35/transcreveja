"""Testes — página /excel: enviar a grelha de poker de dados em PDF e Excel por email."""
from __future__ import annotations

import base64
import io
import re
import uuid
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pytest

import poker_dados

URL = "/api/poker-dados/email"
ORIGEM = {"origin": "http://testserver"}
JOGO = [{"nome": "Ana", "pontos": [10, 0, 7]}, {"nome": "", "pontos": []}, {"nome": "Rui", "pontos": [1]}]


def _email() -> str:
    return f"pytest-{uuid.uuid4().hex[:10]}@ouviescrevi.pt"


@pytest.fixture
def enviados(client, monkeypatch):
    """Resend simulado: nenhum email sai. Limites a zeros em cada teste."""
    import main

    pedidos: list[dict] = []

    class Resposta:
        status_code = 200

    monkeypatch.setenv("RESEND_API_KEY", "re_teste")
    monkeypatch.setattr("email_notify.requests.post", lambda url, **kw: pedidos.append(kw["json"]) or Resposta())
    monkeypatch.setattr(main.RATE_LIMITER, "_hits", type(main.RATE_LIMITER._hits)(list))
    return pedidos


def test_envia_pdf_e_excel_e_nao_guarda_o_endereco(client, enviados):
    import admin_store

    email = _email()
    res = client.post(URL, json={"email": f" {email.upper()} ", "jogadores": JOGO}, headers=ORIGEM)
    assert res.status_code == 200, res.text
    assert enviados[0]["to"] == [email]
    anexos = {a["filename"]: base64.b64decode(a["content"]) for a in enviados[0]["attachments"]}
    assert list(anexos) == ["Poker_de_Dados.pdf", "Poker_de_Dados.xlsx"]
    assert anexos["Poker_de_Dados.pdf"].startswith(b"%PDF-")
    assert zipfile.ZipFile(io.BytesIO(anexos["Poker_de_Dados.xlsx"])).testzip() is None
    assert "Ana" not in enviados[0]["text"] + enviados[0]["subject"]
    registo = admin_store.list_email_notifications(limit=1)[0]
    assert (registo["kind"], registo["recipient"]) == ("poker_dados", "p***@ouviescrevi.pt")


@pytest.mark.parametrize("corpo", [
    {"email": "sem-arroba"},
    {"email": "a@b.pt,c@d.pt"},
    {"email": "Nome<a@b.pt>"},
    {"email": "a@b.pt\r\nBcc: c@d.pt"},
    {"email": "a@b.pt", "jogadores": [{"nome": "Ana", "pontos": [999]}]},
    {"email": "a@b.pt", "jogadores": [{"nome": "Ana", "pontos": [-1]}]},
    {"email": "a@b.pt", "jogadores": [{"nome": "x" * 31}]},
    {"email": "a@b.pt", "jogadores": [{"nome": "Ana", "pontos": [1] * 11}]},
    {"email": "a@b.pt", "jogadores": [{"nome": "Ana"}] * 9},
])
def test_recusa_dados_invalidos(client, enviados, corpo):
    assert client.post(URL, json=corpo, headers=ORIGEM).status_code in (400, 422)
    assert enviados == []


def test_recusa_outros_sites(client, enviados):
    corpo = {"email": _email()}
    assert client.post(URL, json=corpo).status_code == 403
    assert client.post(URL, json=corpo, headers={"origin": "https://outro.example"}).status_code == 403
    assert enviados == []


def test_limites_por_destino_por_pessoa_e_por_dia(client, enviados, monkeypatch):
    import main

    mesmo = _email()
    assert [client.post(URL, json={"email": mesmo}, headers=ORIGEM).status_code for _ in range(4)] == [200, 200, 200, 429]
    assert client.post(URL, json={"email": _email()}, headers=ORIGEM).status_code == 200
    assert client.post(URL, json={"email": _email()}, headers=ORIGEM).status_code == 429  # 6.º pedido na mesma hora
    main.RATE_LIMITER._hits.clear()
    monkeypatch.setattr(main, "RATE_LIMIT_POKER_DAY", 1)
    assert [client.post(URL, json={"email": _email()}, headers=ORIGEM).status_code for _ in range(2)] == [200, 429]


def test_falha_do_servico_de_email_chega_a_pessoa(client, enviados, monkeypatch):
    monkeypatch.setattr("email_notify._send_via_resend", lambda *a: (False, "erro interno"))
    res = client.post(URL, json={"email": _email()}, headers=ORIGEM)
    assert res.status_code == 502 and "erro interno" not in res.text


def test_grelha_totais_empates_e_vazia():
    linhas = poker_dados.linhas_da_grelha([("Ana", [5, 5]), ("", [10]), ("Zé 🎲", [1]), ("Rui", []), ("", [])])
    assert [(l[0], l[-2], l[-1]) for l in linhas] == [
        ("Ana", "10", "1.º"), ("Jogador 2", "10", "1.º"), ("Zé ?", "1", "3.º"), ("Rui", "", "")]
    assert all(len(l) == 13 for l in linhas)
    assert [l[0] for l in poker_dados.linhas_da_grelha([])] == [f"Jogador {i}" for i in range(1, 9)]


def test_pontuacao_igual_a_da_pagina():
    html = (Path(__file__).resolve().parents[2] / "frontend/excel/index.html").read_text(encoding="utf-8")
    pagina = {int(p): nome for nome, p in re.findall(r'<th scope="row">([^<$]+)</th><td>(\d+)</td>', html)}
    assert pagina == poker_dados.COMBINACOES


def _celulas(excel: bytes) -> dict[str, str]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    folha = ElementTree.fromstring(zipfile.ZipFile(io.BytesIO(excel)).read("xl/worksheets/sheet1.xml"))
    return {c.get("r"): "".join(x.text or "" for x in c.iter() if x.tag in (ns + "t", ns + "v")) for c in folha.iter(ns + "c")}


def test_excel_preenchido():
    jogo = [("=1+1 <Ana> & Zé 🎲\x07", [10, 0, 7]), ("", [1]), ("Rui", [10, 7]), ("", [])]
    c = _celulas(poker_dados.criar_excel(jogo))
    assert [c[f"A{l}"] for l in (5, 6, 7, 8, 12)] == ["=1+1 <Ana> & Zé 🎲", "Jogador 2", "Rui", "Jogador 4", "Jogador 8"]
    assert (c["B5"], c["C5"], c["D5"]) == ("Grande Poker (5 iguais)", "", "Poker (4 iguais)")
    assert [(c[f"L{l}"], c[f"M{l}"]) for l in (5, 6, 7, 8)] == [("17", "1"), ("1", "3"), ("17", "1"), ("", "")]
    cheio = _celulas(poker_dados.criar_excel([(f"J{i}", [10] * 10) for i in range(8)]))
    assert cheio["K12"] == "Grande Poker (5 iguais)" and cheio["L12"] == "100"


def test_modelo_do_excel_igual_ao_da_pagina():
    pagina = Path(__file__).resolve().parents[2] / "frontend/excel/Grelha_Poker_de_Dados.xlsx"
    assert poker_dados.MODELO_EXCEL.read_bytes() == pagina.read_bytes()
