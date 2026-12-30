"""Rotas administrativas do backoffice."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

import admin_store as store
from analytics import (
    build_marketing_report,
    build_visit_report,
    get_daily_transcription_outcomes,
    get_daily_transcription_series,
    get_daily_visit_series,
    get_owner_traffic_today,
    get_recent_visits,
    get_top_pages,
    get_visit_stats,
    get_visitor_breakdown,
    mask_ip_label,
    parse_owner_visitor_uids,
    visitor_uid,
)
from cms import get_all_content, get_page_schema, get_seo_overrides, keys_for_page, nav_defaults_for_admin, parse_nav_config, reset_content, update_content
from database import database_backend, use_turso
from security import client_ip

router = APIRouter(prefix="/api/admin", tags=["admin"])
logger = logging.getLogger(__name__)

# Cache curto do dashboard (cold start + Turso remoto = muitas queries).
_DASH_CACHE: dict[str, object] = {"at": 0.0, "payload": None}
_DASH_CACHE_TTL_SEC = 20.0
_CF_CACHE: dict[str, object] = {"at": 0.0, "payload": None}
_CF_CACHE_TTL_SEC = 300.0
_CF_REFRESH_LOCK = threading.Lock()
_CF_REFRESHING = False


def _safe(label: str, fn, default):
    try:
        return fn()
    except Exception as exc:
        logger.exception("dashboard: %s falhou", label)
        return default


def _actor(request: Request) -> str:
    return getattr(request.state, "admin_user", "admin")


def _refresh_cloudflare_cache() -> None:
    global _CF_REFRESHING
    try:
        data = _safe("cloudflare", store.fetch_cloudflare_analytics, None)
        _CF_CACHE["at"] = time.monotonic()
        _CF_CACHE["payload"] = data
    finally:
        with _CF_REFRESH_LOCK:
            _CF_REFRESHING = False


def _cached_cloudflare(*, force: bool = False):
    """Devolve CF em cache; nunca bloqueia no GraphQL (refresh em background)."""
    global _CF_REFRESHING
    now = time.monotonic()
    age = now - float(_CF_CACHE["at"] or 0.0)
    fresh = _CF_CACHE["payload"] is not None and age < _CF_CACHE_TTL_SEC
    if fresh and not force:
        return _CF_CACHE["payload"]

    with _CF_REFRESH_LOCK:
        if not _CF_REFRESHING:
            _CF_REFRESHING = True
            threading.Thread(target=_refresh_cloudflare_cache, daemon=True).start()

    # Stale-while-revalidate: devolve o último payload (ou None no 1.º pedido).
    return _CF_CACHE["payload"]


def _active_jobs_count() -> int:
    try:
        import main as app_main

        return len(
            [
                j
                for j in app_main.export_processing_jobs()
                if (j.get("status") or "") == "processing"
            ]
        )
    except Exception:
        return 0


@router.get("/dashboard")
def admin_dashboard(request: Request, refresh: int = 0):
    """
    Agrega métricas do backoffice.
    Queries independentes correm em paralelo; Cloudflare é stale-while-revalidate
    (nunca bloqueia o path crítico); resposta completa em cache ~20 s
    (bypass com ?refresh=1).
    """
    now = time.monotonic()
    if (
        not refresh
        and _DASH_CACHE["payload"] is not None
        and (now - float(_DASH_CACHE["at"])) < _DASH_CACHE_TTL_SEC
    ):
        payload = dict(_DASH_CACHE["payload"])  # type: ignore[arg-type]
        payload["cached"] = True
        payload["jobs_ativos"] = _active_jobs_count()
        return payload

    t0 = time.monotonic()
    today_s = date.today().isoformat()
    since_24h = (datetime.utcnow() - timedelta(hours=24)).isoformat(timespec="seconds") + "Z"

    # Config primeiro (owner_uids necessários noutros blocos)
    cfg = _safe("config", store.get_config, {})
    owner_uids = parse_owner_visitor_uids(cfg.get("owner_visitor_uids"))

    jobs: dict[str, tuple] = {
        "stats": (get_visit_stats, {}),
        "costs": (store.estimate_costs, {}),
        "conv": (store.conversion_stats, {}),
        "maint": (store.get_maintenance, {}),
        "trans_total": (store.count_transcriptions, 0),
        "trans_hoje": (
            lambda: store.count_transcriptions(day_from=today_s, day_to=today_s),
            0,
        ),
        "trans_erros_hoje": (
            lambda: store.count_transcriptions(
                day_from=today_s, day_to=today_s, status="error"
            ),
            0,
        ),
        "api_errors_24h": (lambda: store.count_api_errors_since(since_24h), 0),
        "utilizadores_total": (store.count_site_users, 0),
        "utilizadores_hoje": (store.count_site_users_today, 0),
        "emails_falhados_24h": (lambda: store.count_email_failures_since(since_24h), 0),
        "visitas_trafego": (lambda: get_owner_traffic_today(owner_uids), {}),
        "visitas_recentes": (lambda: get_recent_visits(10, owner_uids), []),
        "visitantes_distintos": (lambda: get_visitor_breakdown(14, 25, owner_uids), []),
        "owner_ip_labels": (lambda: store.get_owner_ip_labels_list(cfg), []),
        "visitas_diarias": (lambda: get_daily_visit_series(14, owner_uids), []),
        "transcricoes_diarias": (lambda: get_daily_transcription_series(14), []),
        "transcricoes_resultados": (lambda: get_daily_transcription_outcomes(14), []),
        "horas_pico": (lambda: store.peak_hours(7), []),
        "top_paginas": (lambda: get_top_pages(8), []),
        "top_referrers": (lambda: store.top_referrers(8), []),
        "top_utm": (lambda: store.top_utm_campaigns(8), []),
        "devices": (store.device_breakdown, []),
        "conversao_por_idioma": (lambda: store.conversion_by_locale(14), []),
        "banner": (store.get_active_banner, None),
        "sugestoes_nao_lidas": (
            lambda: len(store.list_suggestions(unread_only=True, limit=200)),
            0,
        ),
        "jobs_ativos": (_active_jobs_count, 0),
    }

    results: dict[str, object] = {}
    # Turso remoto: paralelismo ajuda; SQLite local: poucos workers evitam contenção
    workers = 8 if use_turso() else 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_safe, label, fn, default): label
            for label, (fn, default) in jobs.items()
        }
        for fut in as_completed(futures):
            label = futures[fut]
            results[label] = fut.result()

    stats = results.get("stats") or {}
    maint = results.get("maint") or {}
    payload = {
        "manutencao": maint.get("manutencao", False) if isinstance(maint, dict) else False,
        "maintenance_message": (
            maint.get("maintenance_message", "") if isinstance(maint, dict) else ""
        ),
        "block_transcribe_only": (
            maint.get("block_transcribe_only", True) if isinstance(maint, dict) else True
        ),
        "transcricoes_hoje": results.get("trans_hoje", 0),
        "transcricoes_total": results.get("trans_total", 0),
        "transcricoes_erros_hoje": results.get("trans_erros_hoje", 0),
        "api_errors_24h": results.get("api_errors_24h", 0),
        "jobs_ativos": results.get("jobs_ativos", 0),
        "utilizadores_total": results.get("utilizadores_total", 0),
        "utilizadores_hoje": results.get("utilizadores_hoje", 0),
        "emails_falhados_24h": results.get("emails_falhados_24h", 0),
        "visitas": stats,
        "visitas_total": stats.get("visitas_total", 0) if isinstance(stats, dict) else 0,
        "visitas_trafego": results.get("visitas_trafego", {}),
        "visitas_recentes": results.get("visitas_recentes", []),
        "visitantes_distintos": results.get("visitantes_distintos", []),
        "owner_visitor_uids": sorted(owner_uids),
        "owner_ip_labels": results.get("owner_ip_labels", []),
        "charts": {
            "visitas_diarias": results.get("visitas_diarias", []),
            "transcricoes_diarias": results.get("transcricoes_diarias", []),
            "transcricoes_resultados": results.get("transcricoes_resultados", []),
            "horas_pico": results.get("horas_pico", []),
        },
        "top_paginas": results.get("top_paginas", []),
        "top_referrers": results.get("top_referrers", []),
        "top_utm": results.get("top_utm", []),
        "devices": results.get("devices", []),
        "conversao": results.get("conv", {}),
        "conversao_por_idioma": results.get("conversao_por_idioma", []),
        "custos_openai": results.get("costs", {}),
        # Fora do path crítico: stale/None + refresh async (TTL 5 min).
        "cloudflare": _cached_cloudflare(force=bool(refresh)),
        "banner": results.get("banner"),
        "sugestoes_nao_lidas": results.get("sugestoes_nao_lidas", 0),
        "alert_transcriptions_daily": int(cfg.get("alert_transcriptions_daily") or 0),
        "alert_visits_daily": int(cfg.get("alert_visits_daily") or 0),
        "database_backend": database_backend(),
        "database_persistent": use_turso(),
        "cached": False,
        "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
    }
    _DASH_CACHE["at"] = time.monotonic()
    _DASH_CACHE["payload"] = payload
    return payload


@router.get("/me")
def admin_me(request: Request):
    session = getattr(request.state, "admin_session", None) or {}
    return {
        "username": session.get("username") or getattr(request.state, "admin_user", "admin"),
        "role": session.get("role") or "admin",
    }


@router.get("/health")
def admin_health(request: Request):
    import os
    from openai import OpenAI

    oa_client = None
    if os.getenv("OPENAI_API_KEY"):
        try:
            oa_client = OpenAI()
        except Exception:
            oa_client = None
    return store.system_health(oa_client)


@router.get("/transcricoes")
def admin_transcricoes(
    request: Request,
    q: str | None = None,
    status: str | None = None,
    language: str | None = None,
    duplicates_only: bool = False,
    day_from: str | None = None,
    day_to: str | None = None,
    limit: int = 50,
    offset: int = 0,
):
    filters = {
        "q": q,
        "status": status,
        "language": language,
        "duplicates_only": duplicates_only,
        "day_from": day_from,
        "day_to": day_to,
    }
    return {
        "items": store.list_transcriptions(**filters, limit=limit, offset=offset),
        "total": store.count_transcriptions(**filters),
        "stats": store.transcription_stats(**filters),
        "limit": limit,
        "offset": offset,
    }


@router.get("/sugestoes")
def admin_sugestoes(request: Request, unread_only: bool = False, lang: str | None = None):
    return {"items": store.list_suggestions(unread_only=unread_only, lang=lang)}


class SuggestionReadRequest(BaseModel):
    id: int


@router.post("/sugestoes/read")
def admin_sugestao_read(request: Request, body: SuggestionReadRequest):
    store.require_role(getattr(request.state, "admin_session", None), "editor")
    store.mark_suggestion_read(body.id)
    return {"ok": True}


@router.delete("/sugestoes/{suggestion_id}")
def admin_sugestao_delete(request: Request, suggestion_id: int):
    store.require_role(getattr(request.state, "admin_session", None), "editor")
    store.delete_suggestion(suggestion_id)
    store.log_audit(_actor(request), "suggestion_delete", str(suggestion_id))
    return {"ok": True}


@router.post("/test-alert-email")
def admin_test_alert_email(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    result = store.send_test_alert_email(_actor(request))
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error", "Falha no envio"))
    return result


@router.post("/test-activity-email")
def admin_test_activity_email(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    result = store.send_test_activity_email(_actor(request))
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error", "Falha no envio"))
    return result


@router.post("/marketing/send-lifecycle")
def admin_send_lifecycle_email(request: Request, body: dict | None = None):
    """Envia tip semanal ou nudge de quota a utilizadores com marketing_opt_in."""
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    kind = ((body or {}).get("kind") or "weekly_tip").strip()
    limit = int((body or {}).get("limit") or 50)
    from email_notify import send_quota_nudge_email, send_weekly_tip_email

    send_fn = send_weekly_tip_email if kind != "quota_nudge" else send_quota_nudge_email
    recipients = store.list_marketing_opt_in_emails(limit=limit)
    sent = 0
    failed = 0
    for row in recipients:
        ok, _err = send_fn(row.get("email"), row.get("name"))
        if ok:
            sent += 1
        else:
            failed += 1
    store.log_audit(_actor(request), "marketing_lifecycle", f"{kind}:{sent}/{len(recipients)}")
    return {"ok": True, "kind": kind, "recipients": len(recipients), "sent": sent, "failed": failed}


@router.get("/email/status")
def admin_email_status(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    from email_notify import get_email_status

    status = get_email_status()
    cfg = store.get_config()
    raw_to = cfg.get("alert_email_to") or status.get("default_to") or ""
    status["alert_email_to"] = re.sub(r"\s+", "", raw_to.strip())
    status["marketing_opt_in_count"] = len(store.list_marketing_opt_in_emails(limit=5000))
    return status


@router.get("/email/logs")
def admin_email_logs(request: Request, limit: int = 50):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    return {"items": store.list_email_notifications(limit=limit)}


@router.get("/config")
def admin_get_config(request: Request):
    return {"config": store.get_config()}


class ConfigUpdateRequest(BaseModel):
    updates: dict[str, str]


@router.put("/config")
def admin_put_config(request: Request, body: ConfigUpdateRequest):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    cfg = store.set_config(body.updates, _actor(request))
    return {"ok": True, "config": cfg}


@router.post("/visitors/mark-owner")
def admin_mark_owner_visitor(request: Request):
    """Marca o IP atual (backoffice) como visitante da equipa — para separar tráfego teu vs outros."""
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    ip = client_ip(request)
    uid = visitor_uid(ip)
    label = mask_ip_label(ip)
    cfg = store.add_owner_visitor_uid(uid, _actor(request), label)
    return {
        "ok": True,
        "visitor_uid": uid,
        "ip_label": label,
        "owner_visitor_uids": parse_owner_visitor_uids(cfg.get("owner_visitor_uids")),
        "owner_ip_labels": store.get_owner_ip_labels_list(cfg),
    }


@router.post("/team-device")
def admin_team_device(request: Request):
    """Reconhece este aparelho como da equipa em qualquer rede (o token fica no browser)."""
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    ip = client_ip(request)
    store.add_owner_visitor_uid(visitor_uid(ip), _actor(request), mask_ip_label(ip))
    return {"ok": True, "token": store.create_team_device_token(_actor(request))}


@router.post("/weekly-report/test")
def admin_weekly_report_test(request: Request):
    """Envia já o resumo semanal (para ver como fica)."""
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    from email_notify import send_notification_email
    from weekly_report import build_weekly_text

    owners = parse_owner_visitor_uids(store.get_config().get("owner_visitor_uids"))
    assunto, corpo = build_weekly_text(build_marketing_report(owners, days=14))
    ok, err = send_notification_email(corpo, assunto, kind="weekly_report", actor=_actor(request))
    if not ok:
        raise HTTPException(status_code=502, detail=err or "Falha ao enviar.")
    return {"ok": True}


@router.post("/visitors/unmark-owner")
def admin_unmark_owner_visitor(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    ip = client_ip(request)
    uid = visitor_uid(ip)
    cfg = store.remove_owner_visitor_uid(uid, _actor(request))
    return {
        "ok": True,
        "visitor_uid": uid,
        "owner_visitor_uids": parse_owner_visitor_uids(cfg.get("owner_visitor_uids")),
        "owner_ip_labels": store.get_owner_ip_labels_list(cfg),
    }


class MaintenanceRequest(BaseModel):
    manutencao: bool
    maintenance_message: str | None = None
    block_transcribe_only: bool | None = None


@router.put("/maintenance")
def admin_maintenance(request: Request, body: MaintenanceRequest):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    return store.set_maintenance(
        body.manutencao,
        body.maintenance_message,
        body.block_transcribe_only,
        _actor(request),
    )


@router.get("/banners")
def admin_banners(request: Request):
    return {"items": store.list_banners()}


@router.put("/banners")
def admin_save_banner(request: Request, body: dict):
    store.require_role(getattr(request.state, "admin_session", None), "editor")
    return {"ok": True, "banner": store.save_banner(body, _actor(request))}


@router.get("/audit")
def admin_audit(request: Request, limit: int = 50):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    return {"items": store.get_audit_log(limit)}


@router.get("/errors")
def admin_errors(request: Request, limit: int = 50):
    return {"items": store.get_api_errors(limit)}


@router.get("/server-logs")
def admin_server_logs(
    request: Request,
    limit: int = 300,
    q: str = "",
    level: str = "",
    fmt: str = "json",
):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    from log_buffer import format_logs_text, get_memory_logs, tail_log_file

    import main as app_main

    items = get_memory_logs(limit=limit, q=q, level=level)
    file_tail = tail_log_file(app_main.LOG_FILE, limit=min(limit, 400))
    text = format_logs_text(items)
    if file_tail:
        text = (text + "\n\n--- últimas linhas do ficheiro ---\n" + "\n".join(file_tail)).strip()
    if fmt == "text":
        return PlainTextResponse(text or "(sem registos)")
    return {
        "items": items,
        "file_tail": file_tail,
        "text": text,
        "log_file": app_main.LOG_FILE,
    }


@router.get("/processing-jobs")
def admin_processing_jobs(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    import main as app_main

    items = app_main.export_processing_jobs()
    active = [j for j in items if (j.get("status") or "") == "processing"]
    return {
        "items": items,
        "active_count": len(active),
        "total_count": len(items),
    }


@router.get("/users")
def admin_users(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    return {"items": store.list_users()}


class UserCreateRequest(BaseModel):
    username: str
    password: str
    role: str = "editor"


@router.post("/users")
def admin_create_user(request: Request, body: UserCreateRequest):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    try:
        user = store.create_user(body.username, body.password, body.role)
    except ValueError as exc:
        code = str(exc)
        if code == "username_exists":
            raise HTTPException(
                status_code=409,
                detail="Este nome de utilizador já existe.",
            ) from exc
        if code == "username_required":
            raise HTTPException(
                status_code=400,
                detail="Indica um nome de utilizador.",
            ) from exc
        raise HTTPException(status_code=400, detail="Dados inválidos.") from exc
    store.log_audit(_actor(request), "user_create", body.username)
    return {"ok": True, "user": user}


class UserDeleteRequest(BaseModel):
    id: int


@router.delete("/users/{user_id}")
def admin_delete_user(request: Request, user_id: int):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    store.delete_user(user_id)
    store.log_audit(_actor(request), "user_delete", str(user_id))
    return {"ok": True}


class UserUpdateRequest(BaseModel):
    role: str


@router.patch("/users/{user_id}")
def admin_update_user(request: Request, user_id: int, body: UserUpdateRequest):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    try:
        user = store.update_user_role(user_id, body.role)
    except ValueError as exc:
        code = str(exc)
        if code == "not_found":
            raise HTTPException(status_code=404, detail="Utilizador não encontrado.") from exc
        if code == "last_admin":
            raise HTTPException(
                status_code=400,
                detail="Não é possível alterar o papel do único administrador.",
            ) from exc
        raise HTTPException(status_code=400, detail="Papel inválido.") from exc
    store.log_audit(_actor(request), "user_role_update", f"{user.get('username')}:{body.role}")
    return {"ok": True, "user": user}


@router.get("/export/visit-report")
def admin_export_visit_report(request: Request, days: int = 2):
    """JSON compacto dos últimos N dias para análise (partilhar no chat)."""
    store.require_role(getattr(request.state, "admin_session", None), "viewer")
    n_days = max(1, min(int(days or 2), 90))
    try:
        cfg = store.get_config()
        owner_uids = parse_owner_visitor_uids(cfg.get("owner_visitor_uids"))
        report = build_visit_report(owner_uids, days=n_days)
    except Exception as exc:
        logger.exception("export visit-report falhou")
        raise HTTPException(status_code=500, detail=f"Falha ao gerar relatório: {exc}") from exc
    rng = report.get("range") or {}
    day_to = rng.get("to") or rng.get("hoje") or date.today().isoformat()
    return JSONResponse(
        report,
        headers={
            "Content-Disposition": (
                f'attachment; filename="ouviescrevi-visitas-{n_days}d-{day_to}.json"'
            ),
        },
    )


class TestimonialApproveRequest(BaseModel):
    aprovado: bool


@router.get("/testemunhos")
def admin_testemunhos(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "viewer")
    return {"items": store.list_testimonials()}


@router.post("/testemunhos/{testimonial_id}")
def admin_testemunho_approve(request: Request, testimonial_id: int, body: TestimonialApproveRequest):
    store.require_role(getattr(request.state, "admin_session", None), "editor")
    store.set_testimonial_approved(testimonial_id, body.aprovado)
    store.log_audit(_actor(request), "testimonial_approve" if body.aprovado else "testimonial_hide", str(testimonial_id))
    return {"ok": True}


@router.delete("/testemunhos/{testimonial_id}")
def admin_testemunho_delete(request: Request, testimonial_id: int):
    store.require_role(getattr(request.state, "admin_session", None), "editor")
    store.delete_testimonial(testimonial_id)
    store.log_audit(_actor(request), "testimonial_delete", str(testimonial_id))
    return {"ok": True}


@router.get("/chapas")
def admin_chapas(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "viewer")
    return {"items": store.list_chapas()}


@router.post("/chapas/{chapa_id}")
def admin_chapa_approve(request: Request, chapa_id: int, body: TestimonialApproveRequest):
    store.require_role(getattr(request.state, "admin_session", None), "editor")
    store.set_chapa_approved(chapa_id, body.aprovado)
    store.log_audit(_actor(request), "chapa_approve" if body.aprovado else "chapa_hide", str(chapa_id))
    return {"ok": True}


@router.delete("/chapas/{chapa_id}")
def admin_chapa_delete(request: Request, chapa_id: int):
    store.require_role(getattr(request.state, "admin_session", None), "editor")
    store.delete_chapa(chapa_id)
    store.log_audit(_actor(request), "chapa_delete", str(chapa_id))
    return {"ok": True}


# Chave do Claude: sessão com papel próprio (nível 0), que só abre o relatório de marketing.
CLAUDE_KEY_USER = "claude-leitura"
CLAUDE_KEY_DAYS = 180


@router.post("/claude-key")
def admin_create_claude_key(request: Request):
    """Cria (e substitui) a chave só de leitura do relatório de marketing, para análise automática."""
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    store.delete_user_sessions(CLAUDE_KEY_USER, store.CLAUDE_READ_ROLE)
    key = store.create_session(CLAUDE_KEY_USER, store.CLAUDE_READ_ROLE, hours=24 * CLAUDE_KEY_DAYS)
    store.log_audit(_actor(request), "claude_key_create", f"{CLAUDE_KEY_DAYS} dias")
    return {"ok": True, "key": key, "days": CLAUDE_KEY_DAYS}


@router.delete("/claude-key")
def admin_revoke_claude_key(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    store.delete_user_sessions(CLAUDE_KEY_USER, store.CLAUDE_READ_ROLE)
    store.log_audit(_actor(request), "claude_key_revoke", "")
    return {"ok": True}


@router.get("/marketing")
def admin_marketing(request: Request, days: int = 14):
    """Separador Marketing: pessoas por origem (TikTok, Google…), campanha UTM e página de entrada."""
    session = getattr(request.state, "admin_session", None)
    if not (session and session.get("role") == store.CLAUDE_READ_ROLE):
        store.require_role(session, "viewer")
    try:
        from weekly_report import META_AMARELO, META_VERDE

        owner_uids = parse_owner_visitor_uids(store.get_config().get("owner_visitor_uids"))
        report = build_marketing_report(owner_uids, days=days)
        report["meta"] = {"verde": META_VERDE, "amarelo": META_AMARELO}  # um só sítio: weekly_report.py
        return report
    except Exception as exc:
        logger.exception("marketing report falhou")
        raise HTTPException(status_code=500, detail="Não foi possível gerar o relatório de marketing.") from exc


@router.get("/export/{table}")
def admin_export(request: Request, table: str):
    store.require_role(getattr(request.state, "admin_session", None), "viewer")
    if table not in ("visitas", "transcricoes"):
        raise HTTPException(status_code=400, detail="Tabela inválida.")
    csv_data = store.export_csv(table)
    return PlainTextResponse(csv_data, media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="{table}.csv"',
    })


@router.get("/backup")
def admin_backup(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    return JSONResponse(store.backup_json())


@router.get("/site-content")
def admin_get_site_content(request: Request):
    return {
        "content": get_all_content(),
        "keys": sorted(get_all_content().keys()),
        "pages": get_page_schema(),
        "seo": get_seo_overrides(),
        "nav_defaults": nav_defaults_for_admin(),
    }


@router.put("/site-content")
def admin_put_site_content(request: Request, body: dict):
    store.require_role(getattr(request.state, "admin_session", None), "editor")
    updates = body.get("updates") or {}
    if not updates:
        raise HTTPException(status_code=400, detail="Nenhuma alteração enviada.")
    content = update_content(updates)
    store.log_audit(_actor(request), "cms_update", json.dumps(list(updates.keys())[:20]))
    return {"ok": True, "content": content}


@router.post("/site-content/reset")
def admin_reset_site_content(request: Request, body: dict | None = None):
    store.require_role(getattr(request.state, "admin_session", None), "editor")
    page = (body or {}).get("page")
    keys = (body or {}).get("keys")
    if not keys and page:
        keys = keys_for_page(page)
    if not keys:
        raise HTTPException(status_code=400, detail="Nada a repor (indica página ou chaves).")
    if page and not keys_for_page(page) and not (body or {}).get("keys"):
        raise HTTPException(status_code=400, detail="Página desconhecida.")
    content = reset_content(keys)
    store.log_audit(_actor(request), "cms_reset", page or "all")
    return {"ok": True, "content": content}


@router.get("/billing")
def admin_billing_status(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    from billing import billing_config, list_subscriptions

    cfg = store.get_config()
    return {
        "config": {
            "billing_enabled": cfg.get("billing_enabled", "0"),
            "pricing_hidden": cfg.get("pricing_hidden", "1"),
            "stripe_public_key": cfg.get("stripe_public_key", ""),
            "stripe_price_id_pro": cfg.get("stripe_price_id_pro", ""),
            "pro_quota_daily": cfg.get("pro_quota_daily", "200"),
            "pro_price_label": cfg.get("pro_price_label", "9,99 €/mês"),
            "quota_anonymous_daily": cfg.get("quota_anonymous_daily", "3"),
            "quota_registered_daily": cfg.get("quota_registered_daily", "20"),
            "stripe_secret_set": bool(cfg.get("stripe_secret_key") or ""),
            "stripe_webhook_set": bool(cfg.get("stripe_webhook_secret") or ""),
        },
        "status": billing_config(),
        "subscriptions": list_subscriptions(30),
    }


class BillingConfigUpdate(BaseModel):
    updates: dict[str, str]


@router.put("/billing")
def admin_billing_config(request: Request, body: BillingConfigUpdate):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    allowed = {
        "billing_enabled",
        "pricing_hidden",
        "stripe_public_key",
        "stripe_secret_key",
        "stripe_webhook_secret",
        "stripe_price_id_pro",
        "pro_quota_daily",
        "pro_price_label",
        "quota_anonymous_daily",
        "quota_registered_daily",
    }
    updates = {k: v for k, v in body.updates.items() if k in allowed}
    if not updates:
        raise HTTPException(status_code=400, detail="Nada para atualizar.")
    cfg = store.set_config(updates, actor=_actor(request))
    store.log_audit(_actor(request), "billing_config", json.dumps(list(updates.keys())))
    from billing import billing_config

    return {
        "ok": True,
        "status": billing_config(),
        "config": {
            "billing_enabled": cfg.get("billing_enabled", "0"),
            "pricing_hidden": cfg.get("pricing_hidden", "1"),
            "stripe_public_key": cfg.get("stripe_public_key", ""),
            "stripe_price_id_pro": cfg.get("stripe_price_id_pro", ""),
            "pro_quota_daily": cfg.get("pro_quota_daily", "200"),
            "pro_price_label": cfg.get("pro_price_label", "9,99 €/mês"),
            "quota_anonymous_daily": cfg.get("quota_anonymous_daily", "3"),
            "quota_registered_daily": cfg.get("quota_registered_daily", "20"),
            "stripe_secret_set": bool(cfg.get("stripe_secret_key") or ""),
            "stripe_webhook_set": bool(cfg.get("stripe_webhook_secret") or ""),
        },
    }


class AiInsightStatusRequest(BaseModel):
    status: str


@router.post("/ai-insights/generate")
def admin_ai_insights_generate(
    request: Request,
    days: int = 7,
    save: bool = True,
):
    """Gera sugestões via OpenAI a partir de visitas + transcrições e guarda-as."""
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    from ai_insights import generate_ai_insights

    days_n = max(1, min(int(days or 7), 30))
    try:
        result = generate_ai_insights(days=days_n)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("ai-insights generate failed")
        raise HTTPException(status_code=502, detail=f"Falha ao gerar insights: {e}")

    suggestions = result.get("suggestions") or []
    summary = result.get("summary") or ""
    run_id = result.get("run_id") or ""
    saved: list = []
    if save and suggestions:
        saved = store.save_ai_insights(
            suggestions,
            run_id=run_id,
            source_days=days_n,
        )
        store.log_audit(
            _actor(request),
            "ai_insights_generate",
            f"days={days_n} count={len(saved)} run={run_id}",
        )

    return {
        "ok": True,
        "summary": summary,
        "run_id": run_id,
        "model": result.get("model"),
        "days": days_n,
        "count": len(saved) if saved else len(suggestions),
        "suggestions": saved if saved else suggestions,
        "snapshot_totals": result.get("snapshot_totals") or {},
    }


@router.get("/ai-insights")
def admin_ai_insights_list(
    request: Request,
    status: str | None = None,
    limit: int = 50,
):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    items = store.list_ai_insights(status=status, limit=limit)
    return {"ok": True, "items": items, "total": len(items)}


@router.patch("/ai-insights/{item_id}")
def admin_ai_insights_patch(
    request: Request,
    item_id: int,
    body: AiInsightStatusRequest,
):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    try:
        row = store.update_ai_insight_status(item_id, body.status)
    except ValueError:
        raise HTTPException(status_code=400, detail="status inválido (new|saved|done|dismissed)")
    if not row:
        raise HTTPException(status_code=404, detail="Sugestão não encontrada")
    store.log_audit(
        _actor(request),
        "ai_insights_status",
        f"id={item_id} status={body.status}",
    )
    return {"ok": True, "item": row}


@router.delete("/ai-insights/{item_id}")
def admin_ai_insights_delete(request: Request, item_id: int):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    ok = store.delete_ai_insight(item_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Sugestão não encontrada")
    store.log_audit(_actor(request), "ai_insights_delete", str(item_id))
    return {"ok": True}


class AiEstudoStatusRequest(BaseModel):
    status: str


@router.post("/ai-estudo/generate")
def admin_ai_estudo_generate(
    request: Request,
    days: int = 30,
    horizon: int = 14,
    save: bool = True,
):
    """Gera estudo com previsão + sugestões AI e guarda o run."""
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    from ai_estudo import generate_ai_estudo

    days_n = max(7, min(int(days or 30), 90))
    horizon_n = max(3, min(int(horizon or 14), 30))
    try:
        result = generate_ai_estudo(days=days_n, horizon=horizon_n)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("ai-estudo generate failed")
        raise HTTPException(status_code=502, detail=f"Falha ao gerar estudo: {e}")

    suggestions = result.get("suggestions") or []
    run_id = result.get("run_id") or ""
    saved_run: dict | None = None
    if save:
        saved_run = store.save_ai_estudo_run(
            run_id=run_id,
            source_days=days_n,
            horizon_days=horizon_n,
            model=result.get("model") or "",
            summary=result.get("summary") or "",
            trend_label=result.get("trend_label") or "estavel",
            risk_level=result.get("risk_level") or "medio",
            metrics=result.get("metrics") or {},
            series=result.get("series") or {},
            suggestions=suggestions,
        )
        store.log_audit(
            _actor(request),
            "ai_estudo_generate",
            f"days={days_n} horizon={horizon_n} count={len(suggestions)} run={run_id}",
        )

    return {
        "ok": True,
        "summary": result.get("summary") or "",
        "run_id": run_id,
        "model": result.get("model"),
        "days": days_n,
        "horizon": horizon_n,
        "trend_label": result.get("trend_label"),
        "risk_level": result.get("risk_level"),
        "metrics": result.get("metrics") or {},
        "series": result.get("series") or {},
        "count": len((saved_run or {}).get("suggestions") or suggestions),
        "suggestions": (saved_run or {}).get("suggestions") if saved_run else suggestions,
    }


@router.get("/ai-estudo/latest")
def admin_ai_estudo_latest(request: Request):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    run = store.get_latest_ai_estudo_run()
    if not run:
        return {"ok": True, "run": None, "suggestions": []}
    suggestions = store.list_ai_estudo_suggestions(limit=50)
    # Prefer suggestions from latest run; fall back to recent overall
    run_id = run.get("run_id")
    same_run = [s for s in suggestions if s.get("run_id") == run_id]
    return {
        "ok": True,
        "run": run,
        "suggestions": same_run or suggestions,
    }


@router.get("/ai-estudo/suggestions")
def admin_ai_estudo_suggestions_list(
    request: Request,
    status: str | None = None,
    limit: int = 50,
):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    items = store.list_ai_estudo_suggestions(status=status, limit=limit)
    return {"ok": True, "items": items, "total": len(items)}


@router.patch("/ai-estudo/suggestions/{item_id}")
def admin_ai_estudo_suggestions_patch(
    request: Request,
    item_id: int,
    body: AiEstudoStatusRequest,
):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    try:
        row = store.update_ai_estudo_suggestion_status(item_id, body.status)
    except ValueError:
        raise HTTPException(status_code=400, detail="status inválido (new|saved|done|dismissed)")
    if not row:
        raise HTTPException(status_code=404, detail="Sugestão não encontrada")
    store.log_audit(
        _actor(request),
        "ai_estudo_status",
        f"id={item_id} status={body.status}",
    )
    return {"ok": True, "item": row}


@router.delete("/ai-estudo/suggestions/{item_id}")
def admin_ai_estudo_suggestions_delete(request: Request, item_id: int):
    store.require_role(getattr(request.state, "admin_session", None), "admin")
    ok = store.delete_ai_estudo_suggestion(item_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Sugestão não encontrada")
    store.log_audit(_actor(request), "ai_estudo_delete", str(item_id))
    return {"ok": True}
