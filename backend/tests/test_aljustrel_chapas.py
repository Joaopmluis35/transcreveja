"""Chapas (comentários) da página /Aljustrel: só aparecem depois de aprovadas no backoffice."""
from __future__ import annotations

import pytest

import admin_store
from main import RATE_LIMITER

URL = "/api/aljustrel/chapas"
ADMIN_URL = "/api/admin/chapas"
ADMIN = {"Authorization": "Bearer test-admin-token"}
CHAPA = {"historia": "lavai", "nome": "Maria", "texto": "Que saudades!"}


@pytest.fixture(autouse=True)
def limpa():
    RATE_LIMITER._hits.clear()
    yield
    RATE_LIMITER._hits.clear()
    for c in admin_store.list_chapas():
        admin_store.delete_chapa(c["id"])


def test_so_aparece_depois_de_aprovada(client, origin_headers):
    cid = client.post(URL, headers=origin_headers, json={**CHAPA, "nome": "  Maria \n Silva "}).json()["id"]
    assert client.get(URL).json()["items"] == []
    assert client.post(f"{ADMIN_URL}/{cid}", headers=ADMIN, json={"aprovado": True}).status_code == 200
    assert client.get(URL).json()["items"] == [{**CHAPA, "id": cid, "nome": "Maria Silva"}]
    assert client.post(f"{ADMIN_URL}/{cid}", headers=ADMIN, json={"aprovado": False}).status_code == 200
    assert client.get(URL).json()["items"] == []
    assert client.delete(f"{ADMIN_URL}/{cid}", headers=ADMIN).status_code == 200
    assert client.get(ADMIN_URL, headers=ADMIN).json()["items"] == []


def test_recusa_pedidos_errados(client, origin_headers):
    assert client.post(URL, json=CHAPA).status_code == 403
    assert client.post(URL, headers={"Origin": "https://outro.example"}, json=CHAPA).status_code == 403
    assert client.post(URL, headers=origin_headers, json={**CHAPA, "texto": "   "}).status_code == 400
    for mau in ({"texto": "x" * 221}, {"nome": "x" * 31}, {"historia": "<script>"}):
        assert client.post(URL, headers=origin_headers, json={**CHAPA, **mau}).status_code == 422
    assert client.post(URL, headers=origin_headers, json={**CHAPA, "honeypot": "robô"}).json() == {"id": 0}
    assert admin_store.list_chapas() == []


def test_limites_contra_abuso(client, origin_headers, monkeypatch):
    for _ in range(5):
        assert client.post(URL, headers=origin_headers, json=CHAPA).status_code == 200
    assert client.post(URL, headers=origin_headers, json=CHAPA).status_code == 429
    RATE_LIMITER._hits.clear()
    monkeypatch.setattr(admin_store, "CHAPAS_MAX_PENDENTES", 5)
    assert client.post(URL, headers=origin_headers, json=CHAPA).status_code == 503


def test_backoffice_pede_autenticacao(client):
    assert client.get(ADMIN_URL).status_code in (401, 403)
    assert client.post(f"{ADMIN_URL}/1", json={"aprovado": True}).status_code in (401, 403)
    assert client.delete(f"{ADMIN_URL}/1").status_code in (401, 403)


def test_apagar_a_ultima_chapa_liberta_o_numero():
    cid = admin_store.add_chapa("lavai", "Teste", "teste")
    admin_store.delete_chapa(cid)
    assert admin_store.add_chapa("lavai", "Maria", "olá") == cid
