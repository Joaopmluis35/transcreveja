"""Testes — contador de visitas da página /Aljustrel."""
from __future__ import annotations

URL = "/api/aljustrel/visitas"
ORIGEM = {"origin": "http://testserver", "user-agent": "Mozilla/5.0"}


def test_post_soma_e_get_so_le(client):
    antes = client.get(URL, headers=ORIGEM).json()["total"]
    assert client.post(URL, headers=ORIGEM).json() == {"total": antes + 1}
    assert client.post(URL, headers=ORIGEM).json() == {"total": antes + 2}
    assert client.get(URL, headers=ORIGEM).json() == {"total": antes + 2}


def test_robos_nao_contam(client):
    antes = client.get(URL, headers=ORIGEM).json()["total"]
    robo = {**ORIGEM, "user-agent": "facebookexternalhit/1.1"}
    assert client.post(URL, headers=robo).json() == {"total": antes}


def test_so_o_site_pode_somar(client):
    assert client.post(URL, headers={"origin": "https://outro.example"}).status_code == 403
    assert client.post(URL).status_code == 403
