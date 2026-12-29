"""Registo de visitas ao site (page views) com referrer e dispositivo."""
from __future__ import annotations

import hashlib
import ipaddress
import re
from datetime import date, datetime, timedelta
from typing import Any

from database import get_connection, row_to_dict, scalar_int


def _day_str(when: date | None = None) -> str:
    return (when or date.today()).isoformat()


def mask_ip_label(client_ip: str) -> str:
    """Etiqueta legível sem guardar IP completo (ex.: 89.123.45.x)."""
    ip = (client_ip or "unknown").strip()
    if not ip or ip == "unknown":
        return "desconhecido"
    try:
        addr = ipaddress.ip_address(ip)
        if isinstance(addr, ipaddress.IPv4Address):
            parts = ip.split(".")
            if len(parts) == 4:
                return f"{parts[0]}.{parts[1]}.{parts[2]}.x"
        parts = addr.exploded.split(":")
        return ":".join(parts[:3]) + ":…"
    except ValueError:
        return ip[:24] + "…" if len(ip) > 24 else ip


def visitor_uid(client_ip: str) -> str:
    """Identificador estável por IP — permite ver o mesmo visitante em dias diferentes."""
    ip = (client_ip or "unknown").strip()
    return hashlib.sha256(f"uid|{ip}".encode()).hexdigest()[:16]


def parse_owner_visitor_uids(raw: str | None) -> set[str]:
    return {part.strip() for part in (raw or "").split(",") if part.strip()}


_BOT_UA_MARKERS = (
    "googlebot",
    "bingbot",
    "yandexbot",
    "duckduckbot",
    "baiduspider",
    "facebookexternalhit",
    "twitterbot",
    "linkedinbot",
    "slackbot",
    "semrushbot",
    "ahrefsbot",
    "petalbot",
    "applebot",
    "bytespider",
    "gptbot",
    "claudebot",
)

_BOT_IP_PREFIXES = (
    "66.249.",
    "66.102.",
    "64.233.",
    "72.14.",
    "209.85.",
    "157.55.",
    "40.77.",
    "207.46.",
    "17.58.",
)


def is_bot_ip_label(ip_label: str | None) -> bool:
    label = (ip_label or "").strip().lower()
    if not label or label in ("—", "desconhecido", "legado"):
        return False
    return any(label.startswith(prefix) for prefix in _BOT_IP_PREFIXES)


def is_bot_user_agent(user_agent: str | None) -> bool:
    ua = (user_agent or "").lower()
    return any(marker in ua for marker in _BOT_UA_MARKERS)


def is_bot_visit(ip_label: str | None, user_agent: str | None) -> bool:
    return is_bot_ip_label(ip_label) or is_bot_user_agent(user_agent)


def is_legacy_ip_label(ip_label: str | None) -> bool:
    label = (ip_label or "").strip()
    return not label or label in ("—", "desconhecido")


def _bot_sql_condition() -> str:
    ua_checks = " OR ".join(
        f"LOWER(COALESCE(user_agent, '')) LIKE '%{marker}%'" for marker in _BOT_UA_MARKERS[:8]
    )
    ip_checks = " OR ".join(
        f"COALESCE(ip_label, '') LIKE '{prefix}%'" for prefix in _BOT_IP_PREFIXES[:6]
    )
    return f"({ua_checks} OR {ip_checks})"


def _device_type(user_agent: str | None) -> str:
    ua = (user_agent or "").lower()
    if not ua:
        return "desconhecido"
    if "mobile" in ua or "android" in ua or "iphone" in ua:
        return "mobile"
    if "tablet" in ua or "ipad" in ua:
        return "tablet"
    return "desktop"


def record_visit(
    path: str,
    client_ip: str,
    *,
    referrer: str | None = None,
    user_agent: str | None = None,
    utm_source: str | None = None,
    utm_medium: str | None = None,
    utm_campaign: str | None = None,
) -> None:
    path = (path or "/").strip()[:500] or "/"
    day = _day_str()
    uid = visitor_uid(client_ip)
    visitor_hash = hashlib.sha256(f"{client_ip}|{day}".encode()).hexdigest()[:32]
    ip_label = mask_ip_label(client_ip)
    ref = (referrer or "")[:500] or None
    ua = (user_agent or "")[:500] or None
    device = _device_type(ua)
    now = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    us = (utm_source or "").strip()[:80] or None
    um = (utm_medium or "").strip()[:80] or None
    uc = (utm_campaign or "").strip()[:120] or None
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO visitas (
                path, day, visitor_hash, visitor_uid, ip_label, created_at,
                referrer, user_agent, device_type, utm_source, utm_medium, utm_campaign
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (path, day, visitor_hash, uid, ip_label, now, ref, ua, device, us, um, uc),
        )
        conn.commit()
    finally:
        conn.close()


def contador(nome: str, somar: bool = False) -> int:
    """Lê (e, se for pedido, aumenta em 1) um contador público. Não guarda nada sobre quem visita."""
    conn = get_connection()
    try:
        if somar:
            conn.execute(
                "INSERT INTO contadores (nome, total) VALUES (?, 1) ON CONFLICT(nome) DO UPDATE SET total = total + 1",
                (nome,),
            )
            conn.commit()
        row = conn.execute("SELECT total FROM contadores WHERE nome = ?", (nome,)).fetchone()
        return scalar_int(row, "total", index=0) if row else 0
    finally:
        conn.close()


EVENTOS_PERCURSO = ("carregou", "terminou")


def record_event(nome: str, client_ip: str) -> None:
    """Regista um passo do percurso (ex.: «carregou», «terminou») ligado ao mesmo visitante das visitas."""
    if nome not in EVENTOS_PERCURSO:
        return
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO eventos (day, visitor_uid, nome, created_at) VALUES (?, ?, ?, ?)",
            (_day_str(), visitor_uid(client_ip), nome,
             datetime.utcnow().isoformat(timespec="seconds") + "Z"),
        )
        conn.commit()
    finally:
        conn.close()


def _count_visits(since_day: str | None = None) -> int:
    conn = get_connection()
    try:
        if since_day:
            row = conn.execute("SELECT COUNT(*) FROM visitas WHERE day >= ?", (since_day,)).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) FROM visitas").fetchone()
        return scalar_int(row, "COUNT(*)", index=0) if row else 0
    finally:
        conn.close()


def _count_visits_on_day(day: str) -> int:
    conn = get_connection()
    try:
        row = conn.execute("SELECT COUNT(*) FROM visitas WHERE day = ?", (day,)).fetchone()
        return scalar_int(row, "COUNT(*)", index=0) if row else 0
    finally:
        conn.close()


def _count_unique_visitors(since_day: str) -> int:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT COUNT(DISTINCT visitor_hash) FROM visitas WHERE day >= ?",
            (since_day,),
        ).fetchone()
        return scalar_int(row, "COUNT(*)", index=0) if row else 0
    finally:
        conn.close()


def _count_unique_visitors_on_day(day: str) -> int:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT COUNT(DISTINCT visitor_hash) FROM visitas WHERE day = ?",
            (day,),
        ).fetchone()
        return scalar_int(row, "COUNT(*)", index=0) if row else 0
    finally:
        conn.close()


def get_visit_stats() -> dict:
    today = date.today()
    day_7 = (today - timedelta(days=6)).isoformat()
    day_30 = (today - timedelta(days=29)).isoformat()
    today_s = _day_str(today)
    return {
        "visitas_hoje": _count_visits_on_day(today_s),
        "visitantes_unicos_hoje": _count_unique_visitors_on_day(today_s),
        "visitas_7_dias": _count_visits(day_7),
        "visitantes_unicos_7_dias": _count_unique_visitors(day_7),
        "visitas_30_dias": _count_visits(day_30),
        "visitas_total": _count_visits(),
    }


def get_recent_visits(limit: int = 20, owner_uids: set[str] | None = None) -> list[dict]:
    owner_uids = owner_uids or set()
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT path, day, created_at, referrer, device_type, visitor_uid, ip_label, user_agent
            FROM visitas ORDER BY id DESC LIMIT ?
            """,
            (max(1, min(limit, 100)),),
        ).fetchall()
        out = []
        for row in rows:
            item = row_to_dict(row)
            uid = item.get("visitor_uid") or ""
            ip_label = item.get("ip_label")
            item["is_owner"] = uid in owner_uids if uid else False
            item["is_legacy"] = is_legacy_ip_label(ip_label)
            item["is_bot"] = not item["is_owner"] and is_bot_visit(ip_label, item.get("user_agent"))
            item["visitor_label"] = uid[:8] if uid else "—"
            out.append(item)
        return out
    finally:
        conn.close()


def get_visitor_breakdown(days: int = 14, limit: int = 40, owner_uids: set[str] | None = None) -> list[dict]:
    """Agrupa visitas por visitante (IP estável mascarado) nos últimos N dias."""
    owner_uids = owner_uids or set()
    days = max(1, min(days, 90))
    limit = max(1, min(limit, 100))
    since = (date.today() - timedelta(days=days - 1)).isoformat()
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT
              COALESCE(NULLIF(visitor_uid, ''), visitor_hash, '?') AS visitor_id,
              MAX(ip_label) AS ip_label,
              MAX(user_agent) AS user_agent,
              COUNT(*) AS pageviews,
              COUNT(DISTINCT day) AS dias_ativos,
              MIN(created_at) AS first_seen,
              MAX(created_at) AS last_seen,
              MAX(device_type) AS device_type
            FROM visitas
            WHERE day >= ?
            GROUP BY COALESCE(NULLIF(visitor_uid, ''), visitor_hash, '?')
            ORDER BY last_seen DESC
            LIMIT ?
            """,
            (since, limit),
        ).fetchall()
        out = []
        for row in rows:
            item = row_to_dict(row)
            vid = str(item.get("visitor_id") or "")
            ip_label = item.get("ip_label")
            item["visitor_short"] = vid[:8] if vid else "—"
            item["is_owner"] = vid in owner_uids
            item["is_legacy"] = is_legacy_ip_label(ip_label)
            item["is_bot"] = not item["is_owner"] and is_bot_visit(ip_label, item.get("user_agent"))
            if item["is_owner"]:
                item["tipo"] = "equipa"
            elif item["is_bot"]:
                item["tipo"] = "bot"
            else:
                item["tipo"] = "outro"
            out.append(item)
        return out
    finally:
        conn.close()


def get_owner_traffic_today(owner_uids: set[str]) -> dict:
    """Separa visitas/visitantes de hoje entre IPs marcados como equipa e restantes."""
    today_s = _day_str()
    if not owner_uids:
        stats = get_visit_stats()
        return {
            "visitas_tuas_hoje": 0,
            "visitas_outros_hoje": stats.get("visitas_hoje", 0),
            "unicos_tuas_hoje": 0,
            "unicos_outros_hoje": stats.get("visitantes_unicos_hoje", 0),
        }
    placeholders = ",".join("?" for _ in owner_uids)
    params = [today_s, *owner_uids]
    conn = get_connection()
    try:
        total_row = conn.execute(
            "SELECT COUNT(*) AS c FROM visitas WHERE day = ?",
            (today_s,),
        ).fetchone()
        owner_row = conn.execute(
            f"SELECT COUNT(*) AS c FROM visitas WHERE day = ? AND visitor_uid IN ({placeholders})",
            params,
        ).fetchone()
        unicos_row = conn.execute(
            "SELECT COUNT(DISTINCT COALESCE(NULLIF(visitor_uid, ''), visitor_hash)) AS c FROM visitas WHERE day = ?",
            (today_s,),
        ).fetchone()
        owner_unicos_row = conn.execute(
            f"""
            SELECT COUNT(DISTINCT COALESCE(NULLIF(visitor_uid, ''), visitor_hash)) AS c
            FROM visitas WHERE day = ? AND visitor_uid IN ({placeholders})
            """,
            params,
        ).fetchone()
        total = scalar_int(total_row, "c", index=0) if total_row else 0
        owner = scalar_int(owner_row, "c", index=0) if owner_row else 0
        unicos = scalar_int(unicos_row, "c", index=0) if unicos_row else 0
        owner_unicos = scalar_int(owner_unicos_row, "c", index=0) if owner_unicos_row else 0
        return {
            "visitas_tuas_hoje": owner,
            "visitas_outros_hoje": max(0, total - owner),
            "unicos_tuas_hoje": owner_unicos,
            "unicos_outros_hoje": max(0, unicos - owner_unicos),
        }
    finally:
        conn.close()


def _fill_daily_series(rows: list[tuple[str, int]], days: int) -> list[dict]:
    today = date.today()
    start = today - timedelta(days=days - 1)
    by_day = {row[0]: int(row[1]) for row in rows}
    out = []
    for i in range(days):
        d = (start + timedelta(days=i)).isoformat()
        out.append({"day": d, "total": by_day.get(d, 0)})
    return out


def _pair_day_count(row: Any) -> tuple[str, int]:
    d = row_to_dict(row)
    day = str(d.get("day") or "")
    total = d.get("total", d.get("unicos", 0))
    try:
        count = int(total or 0)
    except (TypeError, ValueError):
        count = 0
    return day, count


def get_daily_visit_series(days: int = 14, owner_uids: set[str] | None = None) -> list[dict]:
    days = max(1, min(days, 90))
    since = (date.today() - timedelta(days=days - 1)).isoformat()
    owner_uids = owner_uids or set()
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT day, COUNT(*) AS total FROM visitas
            WHERE day >= ? GROUP BY day ORDER BY day
            """,
            (since,),
        ).fetchall()
        totals = _fill_daily_series([_pair_day_count(r) for r in rows], days)
        unicos_rows = conn.execute(
            """
            SELECT day, COUNT(DISTINCT visitor_hash) AS unicos
            FROM visitas WHERE day >= ? GROUP BY day ORDER BY day
            """,
            (since,),
        ).fetchall()
        unicos_map = {day: count for day, count in (_pair_day_count(r) for r in unicos_rows)}
        bot_cond = _bot_sql_condition()
        tuas_map: dict[str, int] = {}
        bots_map: dict[str, int] = {}
        if owner_uids:
            placeholders = ",".join("?" for _ in owner_uids)
            split_rows = conn.execute(
                f"""
                SELECT day,
                  SUM(CASE WHEN visitor_uid IN ({placeholders}) THEN 1 ELSE 0 END) AS tuas,
                  SUM(CASE WHEN {bot_cond} THEN 1 ELSE 0 END) AS bots
                FROM visitas
                WHERE day >= ?
                GROUP BY day
                """,
                (*owner_uids, since),
            ).fetchall()
        else:
            split_rows = conn.execute(
                f"""
                SELECT day,
                  0 AS tuas,
                  SUM(CASE WHEN {bot_cond} THEN 1 ELSE 0 END) AS bots
                FROM visitas
                WHERE day >= ?
                GROUP BY day
                """,
                (since,),
            ).fetchall()
        for row in split_rows:
            item = row_to_dict(row)
            day = str(item.get("day") or "")
            tuas_map[day] = int(item.get("tuas") or 0)
            bots_map[day] = int(item.get("bots") or 0)
        for item in totals:
            day = item["day"]
            total = int(item.get("total") or 0)
            tuas = tuas_map.get(day, 0)
            bots = bots_map.get(day, 0)
            item["unicos"] = unicos_map.get(day, 0)
            item["tuas"] = tuas
            item["bots"] = bots
            item["outros"] = max(0, total - tuas - bots)
        return totals
    finally:
        conn.close()


def get_daily_transcription_series(days: int = 14) -> list[dict]:
    days = max(1, min(days, 90))
    since = (date.today() - timedelta(days=days - 1)).isoformat()
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT substr(data, 1, 10) AS day, COUNT(*) AS total
            FROM transcricoes WHERE substr(data, 1, 10) >= ?
            GROUP BY substr(data, 1, 10) ORDER BY day
            """,
            (since,),
        ).fetchall()
        return _fill_daily_series([_pair_day_count(r) for r in rows], days)
    finally:
        conn.close()


def get_daily_transcription_outcomes(days: int = 14) -> list[dict]:
    days = max(1, min(days, 90))
    since = (date.today() - timedelta(days=days - 1)).isoformat()
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT substr(data, 1, 10) AS day,
                   SUM(CASE WHEN LOWER(COALESCE(status, 'ok')) = 'ok' THEN 1 ELSE 0 END) AS ok,
                   SUM(CASE WHEN LOWER(COALESCE(status, 'ok')) != 'ok' THEN 1 ELSE 0 END) AS erros
            FROM transcricoes
            WHERE substr(data, 1, 10) >= ?
            GROUP BY substr(data, 1, 10) ORDER BY day
            """,
            (since,),
        ).fetchall()
        by_day: dict[str, dict[str, int]] = {}
        for row in rows:
            d = row_to_dict(row)
            day = str(d.get("day") or "")
            ok = int(d.get("ok") or 0)
            erros = int(d.get("erros") or 0)
            by_day[day] = {"ok": ok, "erros": erros}
        out: list[dict] = []
        for i in range(days):
            d = (date.today() - timedelta(days=days - 1 - i)).isoformat()
            item = by_day.get(d, {"ok": 0, "erros": 0})
            total = item["ok"] + item["erros"]
            out.append(
                {
                    "day": d,
                    "ok": item["ok"],
                    "erros": item["erros"],
                    "total": total,
                    "taxa_ok_pct": round(100 * item["ok"] / total, 1) if total else 0,
                }
            )
        return out
    finally:
        conn.close()


def get_top_pages(limit: int = 8) -> list[dict]:
    conn = get_connection()
    try:
        since = (date.today() - timedelta(days=29)).isoformat()
        rows = conn.execute(
            """
            SELECT path, COUNT(*) AS total FROM visitas
            WHERE day >= ? GROUP BY path ORDER BY total DESC LIMIT ?
            """,
            (since, max(1, min(limit, 20))),
        ).fetchall()
        return [{"path": d.get("path"), "total": int(d.get("total") or 0)} for d in (row_to_dict(row) for row in rows)]
    finally:
        conn.close()


def build_visit_report(
    owner_uids: set[str] | None = None,
    days: int = 2,
) -> dict[str, Any]:
    """Relatório compacto dos últimos N dias para análise (export JSON no backoffice)."""
    from concurrent.futures import ThreadPoolExecutor

    import admin_store as store
    from database import database_backend, use_turso

    owner_uids = owner_uids or set()
    n_days = max(1, min(int(days or 2), 90))
    today = date.today()
    day_list = [(today - timedelta(days=n_days - 1 - i)).isoformat() for i in range(n_days)]
    day_from = day_list[0]
    day_to = day_list[-1]
    placeholders = ",".join("?" for _ in day_list)
    day_params = tuple(day_list)
    now = datetime.utcnow().isoformat(timespec="seconds") + "Z"

    conn = get_connection()
    try:
        # Nota de performance: antes isto fazia 3 queries por dia (COUNT,
        # COUNT DISTINCT e um SELECT completo) + 2 queries agregadas — com N
        # dias e o Turso remoto (round-trip de rede por query) isto facilmente
        # passava das 20-25 queries e explicava os timeouts do export. Agora
        # faz-se UMA única query com todas as linhas do período e o resto é
        # agregado em Python.
        by_day: dict[str, dict[str, int]] = {
            d: {
                "pageviews": 0,
                "unicos": 0,
                "human_pageviews": 0,
                "bot_pageviews": 0,
                "owner_pageviews": 0,
                "legacy_pageviews": 0,
            }
            for d in day_list
        }
        day_unique_ids: dict[str, set[str]] = {d: set() for d in day_list}
        period_unique_ids: set[str] = set()
        visitor_seen: dict[str, tuple[str | None, str | None]] = {}

        period_rows = conn.execute(
            f"""
            SELECT day, visitor_uid, visitor_hash, ip_label, user_agent
            FROM visitas WHERE day IN ({placeholders})
            """,
            day_params,
        ).fetchall()
        for row in period_rows:
            item = row_to_dict(row)
            d = str(item.get("day") or "")
            stats = by_day.get(d)
            if stats is None:
                continue
            uid = item.get("visitor_uid") or ""
            visitor_hash = item.get("visitor_hash") or ""
            vid = uid or visitor_hash
            ip = item.get("ip_label")
            ua = item.get("user_agent")

            stats["pageviews"] += 1
            if vid:
                day_unique_ids[d].add(vid)
                period_unique_ids.add(vid)
                if vid not in visitor_seen:
                    visitor_seen[vid] = (ip, ua)

            is_owner = uid in owner_uids if uid else False
            is_bot = (not is_owner) and is_bot_visit(ip, ua)
            if is_owner:
                stats["owner_pageviews"] += 1
            elif is_bot:
                stats["bot_pageviews"] += 1
            else:
                stats["human_pageviews"] += 1
            if is_legacy_ip_label(ip):
                stats["legacy_pageviews"] += 1

        for d in day_list:
            by_day[d]["unicos"] = len(day_unique_ids[d])

        unicos_period = len(period_unique_ids)
        humans_unicos = 0
        for vid, (ip, ua) in visitor_seen.items():
            if vid in owner_uids:
                continue
            if is_bot_visit(ip, ua):
                continue
            humans_unicos += 1

        pages = [
            row_to_dict(r)
            for r in conn.execute(
                f"""
                SELECT day, path, COUNT(*) AS c FROM visitas
                WHERE day IN ({placeholders}) GROUP BY day, path ORDER BY day, c DESC
                """,
                day_params,
            ).fetchall()
        ]
        devices = [
            row_to_dict(r)
            for r in conn.execute(
                f"""
                SELECT day, COALESCE(device_type,'?') AS device_type, COUNT(*) AS c
                FROM visitas WHERE day IN ({placeholders})
                GROUP BY day, device_type ORDER BY day, c DESC
                """,
                day_params,
            ).fetchall()
        ]
        refs = [
            row_to_dict(r)
            for r in conn.execute(
                f"""
                SELECT day, COALESCE(NULLIF(referrer,''),'(direct)') AS referrer, COUNT(*) AS c
                FROM visitas WHERE day IN ({placeholders})
                GROUP BY day, referrer ORDER BY day, c DESC
                LIMIT 80
                """,
                day_params,
            ).fetchall()
        ]
        hours = [
            row_to_dict(r)
            for r in conn.execute(
                f"""
                SELECT day, substr(created_at,12,2) AS hora, COUNT(*) AS c
                FROM visitas WHERE day IN ({placeholders})
                GROUP BY day, hora ORDER BY day, hora
                """,
                day_params,
            ).fetchall()
        ]
        locales = [
            row_to_dict(r)
            for r in conn.execute(
                f"""
                SELECT day,
                  CASE
                    WHEN path LIKE '/en/%' OR path='/en' THEN 'en'
                    WHEN path LIKE '/es/%' OR path='/es' THEN 'es'
                    WHEN path LIKE '/fr/%' OR path='/fr' THEN 'fr'
                    WHEN path LIKE '/de/%' OR path='/de' THEN 'de'
                    ELSE 'pt'
                  END AS locale,
                  COUNT(*) AS c
                FROM visitas WHERE day IN ({placeholders})
                GROUP BY day, locale ORDER BY day, c DESC
                """,
                day_params,
            ).fetchall()
        ]
        visitors = [
            row_to_dict(r)
            for r in conn.execute(
                f"""
                SELECT COALESCE(NULLIF(visitor_uid,''), visitor_hash,'?') AS visitor_id,
                       MAX(ip_label) AS ip_label, MAX(user_agent) AS user_agent,
                       COUNT(*) AS pageviews, COUNT(DISTINCT day) AS dias,
                       MIN(created_at) AS first_seen, MAX(created_at) AS last_seen,
                       MAX(device_type) AS device_type
                FROM visitas WHERE day IN ({placeholders})
                GROUP BY COALESCE(NULLIF(visitor_uid,''), visitor_hash,'?')
                ORDER BY pageviews DESC LIMIT 60
                """,
                day_params,
            ).fetchall()
        ]
        for v in visitors:
            uid = str(v.get("visitor_id") or "")
            v["is_owner"] = uid in owner_uids
            v["is_legacy"] = is_legacy_ip_label(v.get("ip_label"))
            v["is_bot"] = (not v["is_owner"]) and is_bot_visit(v.get("ip_label"), v.get("user_agent"))
            v["user_agent"] = (v.get("user_agent") or "")[:80]
            v["visitor_id"] = uid[:8] + "…" if len(uid) > 8 else uid

        trans = [
            row_to_dict(r)
            for r in conn.execute(
                f"""
                SELECT substr(data,1,10) AS day, COUNT(*) AS c
                FROM transcricoes WHERE substr(data,1,10) IN ({placeholders}) GROUP BY day
                """,
                day_params,
            ).fetchall()
        ]
    finally:
        conn.close()

    series_days = max(14, n_days)
    locale_days = max(14, n_days)

    # Queries extra em paralelo (cada uma abre a sua conexão Turso).
    with ThreadPoolExecutor(max_workers=6) as pool:
        fut_series = pool.submit(get_daily_visit_series, series_days, owner_uids)
        fut_breakdown = pool.submit(get_visitor_breakdown, n_days, 60, owner_uids)
        fut_conv_locale = pool.submit(store.conversion_by_locale, locale_days)
        fut_stats = pool.submit(get_visit_stats)
        fut_trafego = pool.submit(get_owner_traffic_today, owner_uids)
        fut_conv = pool.submit(store.conversion_stats)
        fut_top = pool.submit(get_top_pages, 10)
        fut_owner_ips = pool.submit(store.get_owner_ip_labels_list)

        series = fut_series.result()
        breakdown_raw = fut_breakdown.result()
        try:
            conv_locale = fut_conv_locale.result()
        except Exception:
            conv_locale = []
        visitas_stats = fut_stats.result()
        trafego_hoje = fut_trafego.result()
        conversao_hoje = fut_conv.result()
        top_pages_30d = fut_top.result()
        owner_ip_labels = fut_owner_ips.result()

    breakdown = [
        {
            "tipo": b.get("tipo"),
            "ip_label": b.get("ip_label"),
            "pageviews": b.get("pageviews"),
            "dias_ativos": b.get("dias_ativos"),
            "device_type": b.get("device_type"),
            "last_seen": b.get("last_seen"),
            "is_owner": b.get("is_owner"),
            "is_bot": b.get("is_bot"),
            "is_legacy": b.get("is_legacy"),
        }
        for b in breakdown_raw
    ]

    totals = {
        "pageviews": sum(v["pageviews"] for v in by_day.values()),
        "unicos": unicos_period,
        "human_unicos_approx": humans_unicos,
        "human_pageviews": sum(v["human_pageviews"] for v in by_day.values()),
        "bot_pageviews": sum(v["bot_pageviews"] for v in by_day.values()),
        "owner_pageviews": sum(v["owner_pageviews"] for v in by_day.values()),
    }
    range_info: dict[str, Any] = {
        "days": n_days,
        "from": day_from,
        "to": day_to,
        "hoje": day_to,
    }
    if n_days >= 2:
        range_info["ontem"] = day_list[-2]

    return {
        "exported_at": now,
        "purpose": f"Análise últimos {n_days} dia(s) — partilhar este JSON no chat Cursor",
        "source": {
            "database_backend": database_backend(),
            "use_turso": use_turso(),
            "note": "turso production" if use_turso() else "local sqlite",
        },
        "range": range_info,
        "by_day": by_day,
        "totals": totals,
        "totals_2d": totals,  # compat
        "visitas": visitas_stats,
        "trafego_hoje": trafego_hoje,
        "conversao_hoje": conversao_hoje,
        "conversao_por_idioma_14d": conv_locale,
        "pages": pages,
        "devices": devices,
        "referrers": refs,
        "hours": hours,
        "locales": locales,
        "visitors_top": visitors,
        "transcriptions": trans,
        "series_14d": series,
        "breakdown": breakdown,
        "breakdown_2d": breakdown,  # compat
        "top_pages_30d": top_pages_30d,
        "owner_uids_count": len(owner_uids),
        "owner_ip_labels": owner_ip_labels,
    }


# --- Marketing: de onde vêm as pessoas ---------------------------------------------------------

_SOURCE_RULES: tuple[tuple[str, str], ...] = (
    ("tiktok", "TikTok"),
    ("google.", "Google"),
    ("bing.", "Bing"),
    ("duckduckgo", "DuckDuckGo"),
    ("chatgpt.com", "ChatGPT"),
    ("openai.com", "ChatGPT"),
    ("perplexity", "Perplexity"),
    ("instagram", "Instagram"),
    ("facebook", "Facebook"),
    ("fb.", "Facebook"),
    ("whatsapp", "WhatsApp"),
    ("wa.me", "WhatsApp"),
    ("t.co", "X"),
    ("twitter", "X"),
    ("x.com", "X"),
    ("linkedin", "LinkedIn"),
    ("youtube", "YouTube"),
    ("reddit", "Reddit"),
)
SOURCE_INTERNAL = "Interno"
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9_./-]+")


def safe_label(value: str | None, limit: int = 60) -> str:
    """Texto vindo do visitante (UTM, página, domínio): só letras, números e -_./ — vai para relatórios e para o Claude."""
    return _UNSAFE_CHARS.sub("", str(value or ""))[:limit]


SOURCE_DIRECT = "Direto / apps"


def classify_source(referrer: str | None, utm_source: str | None = None) -> str:
    """Origem legível de uma visita. Campanha UTM ganha ao referrer; o próprio site é «Interno»."""
    utm = (utm_source or "").strip().lower()
    if utm:
        for marker, label in _SOURCE_RULES:
            if marker.rstrip(".") in utm:
                return label
        return safe_label(utm, 40) or SOURCE_DIRECT
    ref = (referrer or "").strip().lower()
    if not ref:
        return SOURCE_DIRECT
    host = ref.split("//", 1)[-1].split("/", 1)[0].split(":", 1)[0]
    if host.endswith("ouviescrevi.pt"):
        return SOURCE_INTERNAL
    for marker, label in _SOURCE_RULES:
        if marker in host:
            return label
    return safe_label(host.removeprefix("www."), 60) or SOURCE_DIRECT


def build_marketing_report(owner_uids: set[str] | None = None, days: int = 14) -> dict[str, Any]:
    """Visitas humanas (sem bots nem a equipa) por origem, campanha e página de entrada, por dia."""
    owner_uids = owner_uids or set()
    n_days = max(1, min(int(days or 14), 90))
    today = date.today()
    day_list = [(today - timedelta(days=n_days - 1 - i)).isoformat() for i in range(n_days)]
    placeholders = ",".join("?" for _ in day_list)
    conn = get_connection()
    try:
        rows = [
            row_to_dict(r)
            for r in conn.execute(
                f"""
                SELECT day, path, referrer, utm_source, utm_medium, utm_campaign,
                       visitor_uid, visitor_hash, ip_label, user_agent, device_type
                FROM visitas WHERE day IN ({placeholders})
                """,
                tuple(day_list),
            ).fetchall()
        ]
        event_rows = [
            row_to_dict(r)
            for r in conn.execute(
                f"SELECT DISTINCT visitor_uid, nome FROM eventos WHERE day IN ({placeholders})",
                tuple(day_list),
            ).fetchall()
        ]
        trans_rows = [
            row_to_dict(r)
            for r in conn.execute(
                f"""
                SELECT substr(data,1,10) AS day, COUNT(*) AS c FROM transcricoes
                WHERE substr(data,1,10) IN ({placeholders}) GROUP BY day
                """,
                tuple(day_list),
            ).fetchall()
        ]
    finally:
        conn.close()

    trans_by_day = {str(r.get("day")): int(r.get("c") or 0) for r in trans_rows}
    by_day = {
        d: {"day": d, "pageviews": 0, "visitantes": 0, "entradas": 0, "transcricoes": trans_by_day.get(d, 0),
            "origens": {}}
        for d in day_list
    }
    day_visitors: dict[str, set[str]] = {d: set() for d in day_list}
    all_visitors: set[str] = set()
    sources: dict[str, dict[str, Any]] = {}
    utm: dict[tuple[str, str, str], int] = {}
    landing: dict[str, int] = {}
    pages: dict[str, int] = {}
    devices: dict[str, int] = {}
    ignored = {"bots": 0, "equipa": 0}

    for r in rows:
        uid = r.get("visitor_uid") or ""
        if uid and uid in owner_uids:
            ignored["equipa"] += 1
            continue
        if is_bot_visit(r.get("ip_label"), r.get("user_agent")):
            ignored["bots"] += 1
            continue
        d = str(r.get("day") or "")
        if d not in by_day:
            continue
        vid = uid or r.get("visitor_hash") or ""
        path = safe_label(r.get("path") or "/", 80) or "/"
        day = by_day[d]
        day["pageviews"] += 1
        pages[path] = pages.get(path, 0) + 1
        dev = r.get("device_type") or "?"
        devices[dev] = devices.get(dev, 0) + 1
        if vid:
            day_visitors[d].add(vid)
            all_visitors.add(vid)
        src = classify_source(r.get("referrer"), r.get("utm_source"))
        if src == SOURCE_INTERNAL:
            continue
        # Entrada = chegada ao site vinda de fora (não conta navegar entre páginas).
        day["entradas"] += 1
        day["origens"][src] = day["origens"].get(src, 0) + 1
        s = sources.setdefault(src, {"origem": src, "entradas": 0, "_v": set()})
        s["entradas"] += 1
        if vid:
            s["_v"].add(vid)
        landing[path] = landing.get(path, 0) + 1
        if r.get("utm_source") or r.get("utm_medium") or r.get("utm_campaign"):
            key = tuple(safe_label(r.get(k), 40) or "—" for k in ("utm_source", "utm_medium", "utm_campaign"))
            utm[key] = utm.get(key, 0) + 1

    for d in day_list:
        by_day[d]["visitantes"] = len(day_visitors[d])
    # Percurso: das pessoas que entraram, quantas carregaram um ficheiro, terminaram e voltaram noutro dia.
    by_step: dict[str, set[str]] = {n: set() for n in EVENTOS_PERCURSO}
    for r in event_rows:
        uid = r.get("visitor_uid") or ""
        if uid and uid not in owner_uids and r.get("nome") in by_step:
            by_step[str(r["nome"])].add(uid)
    seen_days: dict[str, int] = {}
    for d in day_list:
        for vid in day_visitors[d]:
            seen_days[vid] = seen_days.get(vid, 0) + 1
    percurso = {
        "entraram": len(all_visitors),
        "carregaram": len(by_step["carregou"]),
        "terminaram": len(by_step["terminou"]),
        "voltaram": sum(1 for n in seen_days.values() if n >= 2),
    }
    source_list = sorted(
        ({"origem": s["origem"], "entradas": s["entradas"], "visitantes": len(s["_v"])} for s in sources.values()),
        key=lambda s: -s["entradas"],
    )

    def top(counter: dict, n: int = 15) -> list[tuple]:
        return sorted(counter.items(), key=lambda kv: -kv[1])[:n]

    return {
        "exported_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "range": {"days": n_days, "from": day_list[0], "to": day_list[-1]},
        "nota": "Só pessoas (sem bots nem a equipa). Origem das entradas diretas fiável a partir de 2026-11-23.",
        "totais": {
            "visitantes": len(all_visitors),
            "paginas_vistas": sum(v["pageviews"] for v in by_day.values()),
            "entradas": sum(v["entradas"] for v in by_day.values()),
            "transcricoes": sum(v["transcricoes"] for v in by_day.values()),
            "ignoradas": ignored,
        },
        "percurso": percurso,
        "origens": source_list,
        "por_dia": [by_day[d] for d in day_list],
        "campanhas_utm": [{"source": k[0], "medium": k[1], "campaign": k[2], "entradas": c} for k, c in top(utm)],
        "paginas_de_entrada": [{"pagina": p, "entradas": c} for p, c in top(landing)],
        "paginas_vistas": [{"pagina": p, "visitas": c} for p, c in top(pages)],
        "dispositivos": [{"tipo": k, "visitas": c} for k, c in top(devices, 5)],
    }
