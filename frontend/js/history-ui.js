/**
 * Histórico de transcrições: lista, pesquisa, renomear, partilhar e quota diária.
 */
(function (global) {
  /** Textos visíveis: PT por omissão; EN/ES/FR/DE pelo <html lang>. {x} = valor. */
  var TR = {
   "en": {
    "Pro: {r} de {l} transcrições hoje": "Pro: {r} of {l} transcriptions today",
    "Conta: {r} de {l} transcrições hoje": "Account: {r} of {l} transcriptions today",
    "Anónimo: {r} de {l} transcrições hoje — ": "Anonymous: {r} of {l} transcriptions today — ",
    "Regista-te": "Sign up",
    " para mais": " for more",
    "Nenhuma transcrição corresponde a «{q}».": "No transcription matches «{q}».",
    "Ainda não tens transcrições guardadas nesta conta.": "You don't have any saved transcriptions in this account yet.",
    "1 guardada": "1 saved",
    "{n} guardadas": "{n} saved",
    "Sem nome": "Untitled",
    "Copiar": "Copy",
    "Partilhar": "Share",
    "Renomear": "Rename",
    "Apagar": "Delete",
    "A carregar…": "Loading…",
    "Não foi possível carregar o histórico.": "Couldn't load the history.",
    "Transcrição": "Transcription",
    "Esta transcrição não tem texto.": "This transcription has no text.",
    "Escolhe uma transcrição primeiro.": "Choose a transcription first.",
    "Transcrição aberta no editor.": "Transcription opened in the editor.",
    "Transcrição aberta ao lado.": "Transcription opened alongside.",
    "Erro ao abrir transcrição.": "Error opening the transcription.",
    "Não foi possível copiar neste browser.": "Copying isn't possible in this browser.",
    "Texto copiado.": "Text copied.",
    "Erro ao copiar.": "Error copying.",
    "Erro ao descarregar.": "Error downloading.",
    "Esta transcrição não tem texto suficiente para partilhar.": "This transcription doesn't have enough text to share.",
    "Partilha indisponível neste momento.": "Sharing is unavailable right now.",
    "Link de partilha copiado.": "Share link copied.",
    "Link de partilha criado.": "Share link created.",
    "Erro ao partilhar.": "Error sharing.",
    "Novo nome da transcrição:": "New name for the transcription:",
    "O nome não pode ficar vazio.": "The name can't be empty.",
    "Erro ao renomear.": "Error renaming.",
    "Nome atualizado.": "Name updated.",
    "Apagar esta transcrição do histórico?": "Delete this transcription from the history?",
    "Transcrição apagada.": "Transcription deleted.",
    "Erro ao apagar.": "Error deleting."
   },
   "es": {
    "Pro: {r} de {l} transcrições hoje": "Pro: {r} de {l} transcripciones hoy",
    "Conta: {r} de {l} transcrições hoje": "Cuenta: {r} de {l} transcripciones hoy",
    "Anónimo: {r} de {l} transcrições hoje — ": "Anónimo: {r} de {l} transcripciones hoy — ",
    "Regista-te": "Regístrate",
    " para mais": " para más",
    "Nenhuma transcrição corresponde a «{q}».": "Ninguna transcripción coincide con «{q}».",
    "Ainda não tens transcrições guardadas nesta conta.": "Aún no tienes transcripciones guardadas en esta cuenta.",
    "1 guardada": "1 guardada",
    "{n} guardadas": "{n} guardadas",
    "Sem nome": "Sin nombre",
    "Copiar": "Copiar",
    "Partilhar": "Compartir",
    "Renomear": "Renombrar",
    "Apagar": "Eliminar",
    "A carregar…": "Cargando…",
    "Não foi possível carregar o histórico.": "No se pudo cargar el historial.",
    "Transcrição": "Transcripción",
    "Esta transcrição não tem texto.": "Esta transcripción no tiene texto.",
    "Escolhe uma transcrição primeiro.": "Elige primero una transcripción.",
    "Transcrição aberta no editor.": "Transcripción abierta en el editor.",
    "Transcrição aberta ao lado.": "Transcripción abierta al lado.",
    "Erro ao abrir transcrição.": "Error al abrir la transcripción.",
    "Não foi possível copiar neste browser.": "No se puede copiar en este navegador.",
    "Texto copiado.": "Texto copiado.",
    "Erro ao copiar.": "Error al copiar.",
    "Erro ao descarregar.": "Error al descargar.",
    "Esta transcrição não tem texto suficiente para partilhar.": "Esta transcripción no tiene texto suficiente para compartir.",
    "Partilha indisponível neste momento.": "Compartir no está disponible ahora.",
    "Link de partilha copiado.": "Enlace para compartir copiado.",
    "Link de partilha criado.": "Enlace para compartir creado.",
    "Erro ao partilhar.": "Error al compartir.",
    "Novo nome da transcrição:": "Nuevo nombre de la transcripción:",
    "O nome não pode ficar vazio.": "El nombre no puede quedar vacío.",
    "Erro ao renomear.": "Error al renombrar.",
    "Nome atualizado.": "Nombre actualizado.",
    "Apagar esta transcrição do histórico?": "¿Eliminar esta transcripción del historial?",
    "Transcrição apagada.": "Transcripción eliminada.",
    "Erro ao apagar.": "Error al eliminar."
   },
   "fr": {
    "Pro: {r} de {l} transcrições hoje": "Pro : {r} sur {l} transcriptions aujourd'hui",
    "Conta: {r} de {l} transcrições hoje": "Compte : {r} sur {l} transcriptions aujourd'hui",
    "Anónimo: {r} de {l} transcrições hoje — ": "Anonyme : {r} sur {l} transcriptions aujourd'hui — ",
    "Regista-te": "Inscrivez-vous",
    " para mais": " pour en avoir plus",
    "Nenhuma transcrição corresponde a «{q}».": "Aucune transcription ne correspond à « {q} ».",
    "Ainda não tens transcrições guardadas nesta conta.": "Vous n'avez encore aucune transcription enregistrée dans ce compte.",
    "1 guardada": "1 enregistrée",
    "{n} guardadas": "{n} enregistrées",
    "Sem nome": "Sans nom",
    "Copiar": "Copier",
    "Partilhar": "Partager",
    "Renomear": "Renommer",
    "Apagar": "Supprimer",
    "A carregar…": "Chargement…",
    "Não foi possível carregar o histórico.": "Impossible de charger l'historique.",
    "Transcrição": "Transcription",
    "Esta transcrição não tem texto.": "Cette transcription n'a pas de texte.",
    "Escolhe uma transcrição primeiro.": "Choisissez d'abord une transcription.",
    "Transcrição aberta no editor.": "Transcription ouverte dans l'éditeur.",
    "Transcrição aberta ao lado.": "Transcription ouverte à côté.",
    "Erro ao abrir transcrição.": "Erreur à l'ouverture de la transcription.",
    "Não foi possível copiar neste browser.": "Impossible de copier dans ce navigateur.",
    "Texto copiado.": "Texte copié.",
    "Erro ao copiar.": "Erreur lors de la copie.",
    "Erro ao descarregar.": "Erreur lors du téléchargement.",
    "Esta transcrição não tem texto suficiente para partilhar.": "Cette transcription n'a pas assez de texte pour être partagée.",
    "Partilha indisponível neste momento.": "Le partage est indisponible pour le moment.",
    "Link de partilha copiado.": "Lien de partage copié.",
    "Link de partilha criado.": "Lien de partage créé.",
    "Erro ao partilhar.": "Erreur lors du partage.",
    "Novo nome da transcrição:": "Nouveau nom de la transcription :",
    "O nome não pode ficar vazio.": "Le nom ne peut pas être vide.",
    "Erro ao renomear.": "Erreur lors du renommage.",
    "Nome atualizado.": "Nom mis à jour.",
    "Apagar esta transcrição do histórico?": "Supprimer cette transcription de l'historique ?",
    "Transcrição apagada.": "Transcription supprimée.",
    "Erro ao apagar.": "Erreur lors de la suppression."
   },
   "de": {
    "Pro: {r} de {l} transcrições hoje": "Pro: {r} von {l} Transkriptionen heute",
    "Conta: {r} de {l} transcrições hoje": "Konto: {r} von {l} Transkriptionen heute",
    "Anónimo: {r} de {l} transcrições hoje — ": "Anonym: {r} von {l} Transkriptionen heute — ",
    "Regista-te": "Registriere dich",
    " para mais": " für mehr",
    "Nenhuma transcrição corresponde a «{q}».": "Keine Transkription passt zu «{q}».",
    "Ainda não tens transcrições guardadas nesta conta.": "Du hast in diesem Konto noch keine gespeicherten Transkriptionen.",
    "1 guardada": "1 gespeichert",
    "{n} guardadas": "{n} gespeichert",
    "Sem nome": "Ohne Namen",
    "Copiar": "Kopieren",
    "Partilhar": "Teilen",
    "Renomear": "Umbenennen",
    "Apagar": "Löschen",
    "A carregar…": "Wird geladen…",
    "Não foi possível carregar o histórico.": "Der Verlauf konnte nicht geladen werden.",
    "Transcrição": "Transkription",
    "Esta transcrição não tem texto.": "Diese Transkription hat keinen Text.",
    "Escolhe uma transcrição primeiro.": "Wähle zuerst eine Transkription.",
    "Transcrição aberta no editor.": "Transkription im Editor geöffnet.",
    "Transcrição aberta ao lado.": "Transkription daneben geöffnet.",
    "Erro ao abrir transcrição.": "Fehler beim Öffnen der Transkription.",
    "Não foi possível copiar neste browser.": "Kopieren ist in diesem Browser nicht möglich.",
    "Texto copiado.": "Text kopiert.",
    "Erro ao copiar.": "Fehler beim Kopieren.",
    "Erro ao descarregar.": "Fehler beim Herunterladen.",
    "Esta transcrição não tem texto suficiente para partilhar.": "Diese Transkription hat nicht genug Text zum Teilen.",
    "Partilha indisponível neste momento.": "Teilen ist gerade nicht verfügbar.",
    "Link de partilha copiado.": "Teilen-Link kopiert.",
    "Link de partilha criado.": "Teilen-Link erstellt.",
    "Erro ao partilhar.": "Fehler beim Teilen.",
    "Novo nome da transcrição:": "Neuer Name der Transkription:",
    "O nome não pode ficar vazio.": "Der Name darf nicht leer sein.",
    "Erro ao renomear.": "Fehler beim Umbenennen.",
    "Nome atualizado.": "Name aktualisiert.",
    "Apagar esta transcrição do histórico?": "Diese Transkription aus dem Verlauf löschen?",
    "Transcrição apagada.": "Transkription gelöscht.",
    "Erro ao apagar.": "Fehler beim Löschen."
   }
  };
  var LANG = (document.documentElement.lang || "pt").slice(0, 2).toLowerCase();
  function L(pt, vars) {
    var s = (TR[LANG] && TR[LANG][pt]) || pt;
    if (vars) Object.keys(vars).forEach(function (k) { s = s.split("{" + k + "}").join(vars[k]); });
    return s;
  }

  var searchTimer = null;
  var lastQuery = "";
  var loadedReader = null;

  function isSiteUser() {
    var role = (function () {
      try {
        return localStorage.getItem("ouviescrevi_site_role") || sessionStorage.getItem("ouviescrevi_site_role");
      } catch (e) {
        return sessionStorage.getItem("ouviescrevi_site_role");
      }
    })();
    var sess = (function () {
      try {
        return localStorage.getItem("ouviescrevi_site_session") || sessionStorage.getItem("ouviescrevi_site_session");
      } catch (e) {
        return sessionStorage.getItem("ouviescrevi_site_session");
      }
    })();
    return role === "user" && !!sess;
  }

  function formatDate(iso) {
    if (!iso) return "—";
    return iso.replace("T", " ").slice(0, 16);
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function toast(msg, kind) {
    if (global.OuviescreviUI && global.OuviescreviUI.toast) {
      global.OuviescreviUI.toast(msg, kind || "info");
    }
  }

  async function fetchUsage() {
    if (!global.OuviescreviAPI) return null;
    await global.OuviescreviAPI.init();
    var res = await fetch(global.OuviescreviAPI.getBase() + "/api/usage", {
      headers: global.OuviescreviAPI.authHeaders(),
    });
    if (!res.ok) return null;
    return res.json();
  }

  function renderQuota(quota) {
    var el = document.getElementById("quotaBadge");
    if (!el) return;
    if (!quota || quota.unlimited) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    var rem = quota.remaining;
    var lim = quota.limit;
    if (lim <= 0) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    if (quota.plan === "pro") {
      el.textContent = L("Pro: {r} de {l} transcrições hoje", { r: rem, l: lim });
    } else if (quota.tier === "registered") {
      el.textContent = L("Conta: {r} de {l} transcrições hoje", { r: rem, l: lim });
    } else {
      el.innerHTML =
        L("Anónimo: {r} de {l} transcrições hoje — ", { r: rem, l: lim }) +
        '<a href="#" class="oe-quota-badge__link" data-oe-register>' + L("Regista-te") + "</a>" + L(" para mais");
    }
    el.classList.remove("hidden");
    if (quota.remaining === 0) el.classList.add("oe-quota-badge--warn");
    else el.classList.remove("oe-quota-badge--warn");
  }

  async function refreshQuota() {
    try {
      var quota = await fetchUsage();
      renderQuota(quota);
      return quota;
    } catch (e) {
      return null;
    }
  }

  function currentSearchQuery() {
    var input = document.getElementById("historySearch");
    return input ? String(input.value || "").trim() : "";
  }

  function syncEmptyState(items, query) {
    var empty = document.getElementById("historyEmpty");
    if (!empty) return;
    if (items && items.length) {
      empty.classList.add("hidden");
      return;
    }
    empty.classList.remove("hidden");
    empty.textContent = query
      ? L("Nenhuma transcrição corresponde a «{q}».", { q: query })
      : L("Ainda não tens transcrições guardadas nesta conta.");
  }

  function setHistoryCount(n) {
    var el = document.getElementById("historyCount");
    if (!el) return;
    if (!n) {
      el.hidden = true;
      el.textContent = "";
      return;
    }
    el.hidden = false;
    el.textContent = n === 1 ? L("1 guardada") : L("{n} guardadas", { n: n });
  }

  function setRowBusy(li, busy) {
    if (!li) return;
    li.classList.toggle("is-busy", !!busy);
    li.querySelectorAll("button").forEach(function (btn) {
      btn.disabled = !!busy;
    });
  }

  async function fetchHistoryRow(id) {
    await global.OuviescreviAPI.init();
    var res = await fetch(global.OuviescreviAPI.getBase() + "/api/auth/history/" + id, {
      headers: global.OuviescreviAPI.authHeaders(),
    });
    if (!res.ok) throw new Error();
    return res.json();
  }

  function historyText(row) {
    return (row.formatted || row.transcription || "").trim();
  }

  function renderHistoryItems(items) {
    var list = document.getElementById("historyList");
    if (!list) return;
    list.innerHTML = "";
    setHistoryCount(items.length);
    items.forEach(function (row) {
      var li = document.createElement("li");
      li.className = "oe-history-item";
      li.dataset.id = String(row.id);
      var name = row.filename || L("Sem nome");
      var preview = (row.preview || "").replace(/\s+/g, " ").trim();
      li.innerHTML =
        '<button type="button" class="oe-history-item__open oe-history-tool">' +
        '<span class="oe-history-item__name">' +
        escapeHtml(name) +
        "</span>" +
        '<span class="oe-history-item__meta">' +
        formatDate(row.created_at) +
        "</span>" +
        (preview
          ? '<span class="oe-history-item__preview">' + escapeHtml(preview) + "</span>"
          : "") +
        "</button>" +
        '<div class="oe-history-item__actions">' +
        '<button type="button" class="oe-history-item__copy oe-history-tool">' + L("Copiar") + '</button>' +
        '<button type="button" class="oe-history-item__txt oe-history-tool">TXT</button>' +
        '<button type="button" class="oe-history-item__share oe-history-tool">' + L("Partilhar") + '</button>' +
        '<button type="button" class="oe-history-item__rename oe-history-tool">' + L("Renomear") + '</button>' +
        '<button type="button" class="oe-history-item__del oe-history-tool">' + L("Apagar") + '</button>' +
        "</div>";
      li.querySelector(".oe-history-item__open").addEventListener("click", function () {
        openHistoryItem(row.id, li);
      });
      li.querySelector(".oe-history-item__copy").addEventListener("click", function (e) {
        e.stopPropagation();
        copyHistoryItem(row.id, li);
      });
      li.querySelector(".oe-history-item__txt").addEventListener("click", function (e) {
        e.stopPropagation();
        downloadHistoryItem(row.id, name, li);
      });
      li.querySelector(".oe-history-item__share").addEventListener("click", function (e) {
        e.stopPropagation();
        shareHistoryItem(row.id, name, li);
      });
      li.querySelector(".oe-history-item__rename").addEventListener("click", function (e) {
        e.stopPropagation();
        renameHistoryItem(row.id, name, li);
      });
      li.querySelector(".oe-history-item__del").addEventListener("click", function (e) {
        e.stopPropagation();
        deleteHistoryItem(row.id, li);
      });
      list.appendChild(li);
    });
  }

  async function loadHistory(query) {
    var panel = document.getElementById("historyPanel");
    var list = document.getElementById("historyList");
    var empty = document.getElementById("historyEmpty");
    if (!panel || !list) return;

    if (!isSiteUser()) {
      panel.classList.add("hidden");
      return;
    }

    panel.classList.remove("hidden");
    var q = typeof query === "string" ? query.trim() : currentSearchQuery();
    lastQuery = q;
    list.innerHTML = "<li class='oe-history-loading'><span class='oe-history-loading__spinner' aria-hidden='true'></span><span>" + L("A carregar…") + "</span></li>";
    if (empty) empty.classList.add("hidden");

    try {
      await global.OuviescreviAPI.init();
      var histLimit = 100;
      try {
        var meRes = await fetch(global.OuviescreviAPI.getBase() + "/api/auth/me", {
          headers: global.OuviescreviAPI.authHeaders(),
        });
        if (meRes.ok) {
          var me = await meRes.json();
          if (me && (me.plan === "pro" || me.is_pro)) histLimit = 200;
        }
      } catch (eMe) {}
      var url =
        global.OuviescreviAPI.getBase() +
        "/api/auth/history?limit=" +
        histLimit +
        (q ? "&q=" + encodeURIComponent(q) : "");
      var res = await fetch(url, {
        headers: global.OuviescreviAPI.authHeaders(),
      });
      if (!res.ok) throw new Error();
      var data = await res.json();
      var items = data.items || [];
      if (!items.length) {
        list.innerHTML = "";
        setHistoryCount(0);
        syncEmptyState(items, q);
        return;
      }
      syncEmptyState(items, q);
      renderHistoryItems(items);
    } catch (e) {
      list.innerHTML = "<li class='oe-history-empty'>" + L("Não foi possível carregar o histórico.") + "</li>";
    }
  }

  function showHistoryReader(row, li) {
    var empty = document.getElementById("historyReaderEmpty");
    var view = document.getElementById("historyReaderView");
    var title = document.getElementById("historyReaderTitle");
    var meta = document.getElementById("historyReaderMeta");
    var textEl = document.getElementById("historyReaderText");
    var text = historyText(row);
    loadedReader = { text: text, filename: row.filename || "" };
    if (title) title.textContent = row.filename || L("Transcrição");
    if (meta) meta.textContent = formatDate(row.created_at);
    if (textEl) textEl.textContent = text || L("Esta transcrição não tem texto.");
    if (view) view.classList.remove("hidden");
    if (empty) empty.hidden = true;
    document.querySelectorAll(".oe-history-item.is-selected").forEach(function (el) {
      el.classList.remove("is-selected");
    });
    if (li) li.classList.add("is-selected");
  }

  function useReaderInEditor() {
    if (!loadedReader || !loadedReader.text) {
      toast(L("Escolhe uma transcrição primeiro."), "error");
      return;
    }
    if (typeof global.definirTranscricao === "function") {
      global.definirTranscricao(loadedReader.text);
    } else {
      var ta = document.getElementById("transcriptionText");
      if (ta) ta.value = loadedReader.text;
    }
    var output = document.getElementById("output");
    if (output) {
      output.classList.remove("hidden");
      output.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    document.querySelectorAll("[data-oe-nav]").forEach(function (btn) {
      btn.classList.toggle("is-active", btn.getAttribute("data-oe-nav") === "transcribe");
    });
    toast(L("Transcrição aberta no editor."), "success");
  }

  function syncAccountNav() {
    var on = isSiteUser();
    document.body.classList.toggle("oe-logged-in", on);
    var nav = document.getElementById("oeAccountNav");
    if (nav) nav.hidden = !on;
  }

  function setAccountSection(name) {
    document.querySelectorAll("[data-oe-nav]").forEach(function (btn) {
      btn.classList.toggle("is-active", btn.getAttribute("data-oe-nav") === name);
    });
    var target = name === "history"
      ? document.getElementById("historyPanel")
      : document.querySelector(".oe-home-workspace");
    if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function openHistoryItem(id, li) {
    setRowBusy(li, true);
    try {
      var row = await fetchHistoryRow(id);
      showHistoryReader(row, li);
      toast(L("Transcrição aberta ao lado."), "success");
    } catch (e) {
      toast(L("Erro ao abrir transcrição."), "error");
    } finally {
      setRowBusy(li, false);
    }
  }

  async function copyHistoryItem(id, li) {
    setRowBusy(li, true);
    try {
      var row = await fetchHistoryRow(id);
      var text = historyText(row);
      if (!text) {
        toast(L("Esta transcrição não tem texto."), "error");
        return;
      }
      if (!navigator.clipboard || !navigator.clipboard.writeText) {
        toast(L("Não foi possível copiar neste browser."), "error");
        return;
      }
      await navigator.clipboard.writeText(text);
      toast(L("Texto copiado."), "success");
    } catch (e) {
      toast(L("Erro ao copiar."), "error");
    } finally {
      setRowBusy(li, false);
    }
  }

  async function downloadHistoryItem(id, fallbackName, li) {
    setRowBusy(li, true);
    try {
      var row = await fetchHistoryRow(id);
      var text = historyText(row);
      if (!text) {
        toast(L("Esta transcrição não tem texto."), "error");
        return;
      }
      var base = String(row.filename || fallbackName || "transcricao").replace(/\.[^.]+$/, "");
      var blob = new Blob([text], { type: "text/plain;charset=utf-8" });
      var a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = base + ".txt";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(a.href);
    } catch (e) {
      toast(L("Erro ao descarregar."), "error");
    } finally {
      setRowBusy(li, false);
    }
  }

  async function shareHistoryItem(id, fallbackTitle) {
    try {
      await global.OuviescreviAPI.init();
      var res = await fetch(global.OuviescreviAPI.getBase() + "/api/auth/history/" + id, {
        headers: global.OuviescreviAPI.authHeaders(),
      });
      if (!res.ok) throw new Error();
      var row = await res.json();
      var text = (row.formatted || row.transcription || "").trim();
      if (text.length < 20) {
        toast(L("Esta transcrição não tem texto suficiente para partilhar."), "error");
        return;
      }
      if (!global.OuviescreviShare || !global.OuviescreviShare.createShare) {
        toast(L("Partilha indisponível neste momento."), "error");
        return;
      }
      var title = (row.filename || fallbackTitle || L("Transcrição")).trim();
      var data = await global.OuviescreviShare.createShare(text, title);
      var url = data && data.url;
      if (url && navigator.clipboard && navigator.clipboard.writeText) {
        try {
          await navigator.clipboard.writeText(url);
        } catch (eClip) {}
      }
      toast(url ? L("Link de partilha copiado.") : L("Link de partilha criado."), "success");
      if (url && navigator.share) {
        try {
          await navigator.share({ title: title, url: url });
        } catch (eShare) {}
      }
    } catch (e) {
      toast((e && e.message) || L("Erro ao partilhar."), "error");
    }
  }

  async function renameHistoryItem(id, currentName, li) {
    var next = window.prompt(L("Novo nome da transcrição:"), currentName || "");
    if (next === null) return;
    next = String(next).trim();
    if (!next) {
      toast(L("O nome não pode ficar vazio."), "error");
      return;
    }
    if (next === currentName) return;
    try {
      await global.OuviescreviAPI.init();
      var res = await fetch(global.OuviescreviAPI.getBase() + "/api/auth/history/" + id, {
        method: "PATCH",
        headers: global.OuviescreviAPI.authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ filename: next }),
      });
      var data = await res.json().catch(function () {
        return {};
      });
      if (!res.ok) throw new Error(data.detail || L("Erro ao renomear."));
      var nameEl = li && li.querySelector(".oe-history-item__name");
      if (nameEl) nameEl.textContent = data.filename || next;
      toast(L("Nome atualizado."), "success");
    } catch (e) {
      toast((e && e.message) || L("Erro ao renomear."), "error");
    }
  }

  async function deleteHistoryItem(id, li) {
    if (!confirm(L("Apagar esta transcrição do histórico?"))) return;
    try {
      await global.OuviescreviAPI.init();
      var res = await fetch(global.OuviescreviAPI.getBase() + "/api/auth/history/" + id, {
        method: "DELETE",
        headers: global.OuviescreviAPI.authHeaders(),
      });
      if (!res.ok) throw new Error();
      if (li && li.parentNode) li.parentNode.removeChild(li);
      var list = document.getElementById("historyList");
      if (list && !list.querySelector(".oe-history-item")) {
        setHistoryCount(0);
        syncEmptyState([], lastQuery);
      } else if (list) {
        setHistoryCount(list.querySelectorAll(".oe-history-item").length);
      }
      toast(L("Transcrição apagada."), "success");
    } catch (e) {
      toast(L("Erro ao apagar."), "error");
    }
  }

  function scheduleSearch() {
    if (searchTimer) clearTimeout(searchTimer);
    searchTimer = setTimeout(function () {
      loadHistory(currentSearchQuery());
    }, 280);
  }

  function refresh() {
    refreshQuota();
    loadHistory(currentSearchQuery());
  }

  function bind() {
    var btn = document.getElementById("btnRefreshHistory");
    if (btn) btn.addEventListener("click", function () {
      loadHistory(currentSearchQuery());
    });
    var search = document.getElementById("historySearch");
    if (search) {
      search.addEventListener("input", scheduleSearch);
      search.addEventListener("keydown", function (e) {
        if (e.key === "Enter") {
          e.preventDefault();
          if (searchTimer) clearTimeout(searchTimer);
          loadHistory(currentSearchQuery());
        }
      });
    }
    var clearBtn = document.getElementById("btnClearHistorySearch");
    if (clearBtn) {
      clearBtn.addEventListener("click", function () {
        var input = document.getElementById("historySearch");
        if (input) input.value = "";
        loadHistory("");
      });
    }
    var quotaEl = document.getElementById("quotaBadge");
    if (quotaEl) {
      quotaEl.addEventListener("click", function (e) {
        var link = e.target.closest("[data-oe-register]");
        if (!link) return;
        e.preventDefault();
        if (global.OuviescreviAuth && global.OuviescreviAuth.openModal) {
          global.OuviescreviAuth.openModal("register");
        }
      });
    }
    document.addEventListener("oe-auth-change", function () {
      syncAccountNav();
      refresh();
    });
    var useBtn = document.getElementById("historyReaderUse");
    if (useBtn) useBtn.addEventListener("click", useReaderInEditor);
    document.querySelectorAll("[data-oe-nav]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        setAccountSection(btn.getAttribute("data-oe-nav"));
      });
    });
  }

  function init() {
    bind();
    syncAccountNav();
    refresh();
  }

  global.OuviescreviHistory = {
    init: init,
    refresh: refresh,
    refreshQuota: refreshQuota,
    loadHistory: loadHistory,
  };
})(window);
