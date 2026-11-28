/* Assistente de ajuda (28/11): bolha «Ajuda» no canto de cada página. Pergunta ao /help-chat da API, que só responde
   sobre o Ouviescrevi com os limites e preços reais. Carregado pelo ouviescrevi-ui.js (mountHelpAssistant).
   v2: aspeto de conversa com IA (avatar, sugestões rápidas), «a escrever…» animado com mensagens que mudam enquanto
   espera (o servidor grátis pode demorar ~1 min a acordar) e a resposta a aparecer aos poucos. */
(function (global) {
  "use strict";
  if (global.OuviescreviHelp) return;
  var doc = global.document;
  var lang = ((doc.documentElement.getAttribute("lang") || "pt").slice(0, 2) || "pt").toLowerCase();
  var T = {
    pt: { open: "Pergunta à IA", title: "Assistente Ouviescrevi", sub: "IA · responde em segundos", hello: "Olá! 👋 Sou o assistente do Ouviescrevi. Em que posso ajudar?", ph: "Escreve a tua pergunta…", send: "Enviar", close: "Fechar", err: "Não consegui responder agora. Tenta outra vez ou escreve para ouviescrevi@gmail.com.", note: "Respostas da IA: podem ter erros. Não escrevas dados pessoais.",
          wait: ["A pensar…", "A procurar a melhor resposta…", "Quase pronto…", "O servidor está a acordar, só mais um pouco…", "Ainda aqui! A primeira resposta do dia pode levar até 1 minuto."],
          chips: ["É grátis?", "Que formatos aceitam?", "Os meus ficheiros ficam guardados?", "Como transcrevo um vídeo?"] },
    en: { open: "Ask the AI", title: "Ouviescrevi assistant", sub: "AI · answers in seconds", hello: "Hi! 👋 I'm the Ouviescrevi assistant. How can I help?", ph: "Type your question…", send: "Send", close: "Close", err: "I couldn't answer right now. Try again or email ouviescrevi@gmail.com.", note: "AI answers may contain mistakes. Don't share personal data.",
          wait: ["Thinking…", "Looking for the best answer…", "Almost there…", "The server is waking up, just a moment…", "Still here! The first answer of the day can take up to 1 minute."],
          chips: ["Is it free?", "Which formats do you accept?", "Are my files stored?", "How do I transcribe a video?"] },
    es: { open: "Pregunta a la IA", title: "Asistente Ouviescrevi", sub: "IA · responde en segundos", hello: "¡Hola! 👋 Soy el asistente de Ouviescrevi. ¿En qué te ayudo?", ph: "Escribe tu pregunta…", send: "Enviar", close: "Cerrar", err: "No he podido responder ahora. Inténtalo de nuevo o escribe a ouviescrevi@gmail.com.", note: "Respuestas de IA: pueden tener errores. No escribas datos personales.",
          wait: ["Pensando…", "Buscando la mejor respuesta…", "Casi listo…", "El servidor se está despertando, un momento…", "¡Sigo aquí! La primera respuesta del día puede tardar hasta 1 minuto."],
          chips: ["¿Es gratis?", "¿Qué formatos aceptáis?", "¿Se guardan mis archivos?", "¿Cómo transcribo un vídeo?"] },
    fr: { open: "Demander à l'IA", title: "Assistant Ouviescrevi", sub: "IA · répond en quelques secondes", hello: "Bonjour ! 👋 Je suis l'assistant d'Ouviescrevi. Comment puis-je aider ?", ph: "Écrivez votre question…", send: "Envoyer", close: "Fermer", err: "Je n'ai pas pu répondre. Réessayez ou écrivez à ouviescrevi@gmail.com.", note: "Réponses de l'IA : elles peuvent contenir des erreurs. N'écrivez pas de données personnelles.",
          wait: ["Réflexion…", "Je cherche la meilleure réponse…", "Presque prêt…", "Le serveur se réveille, encore un instant…", "Toujours là ! La première réponse du jour peut prendre jusqu'à 1 minute."],
          chips: ["C'est gratuit ?", "Quels formats acceptez-vous ?", "Mes fichiers sont-ils conservés ?", "Comment transcrire une vidéo ?"] },
    de: { open: "KI fragen", title: "Ouviescrevi-Assistent", sub: "KI · antwortet in Sekunden", hello: "Hallo! 👋 Ich bin der Ouviescrevi-Assistent. Wie kann ich helfen?", ph: "Deine Frage…", send: "Senden", close: "Schließen", err: "Ich konnte gerade nicht antworten. Versuch es erneut oder schreib an ouviescrevi@gmail.com.", note: "KI-Antworten können Fehler enthalten. Gib keine persönlichen Daten ein.",
          wait: ["Denke nach…", "Suche die beste Antwort…", "Gleich fertig…", "Der Server wacht auf, einen Moment…", "Noch da! Die erste Antwort des Tages kann bis zu 1 Minute dauern."],
          chips: ["Ist es kostenlos?", "Welche Formate gehen?", "Werden meine Dateien gespeichert?", "Wie transkribiere ich ein Video?"] }
  };
  if (!T[lang]) lang = "pt";   // língua desconhecida: português
  var L = T[lang];
  var calm = global.matchMedia && global.matchMedia("(prefers-reduced-motion: reduce)").matches;

  var css =
    ":host{--a:var(--oe-purple,#1d4a8f);--ad:var(--oe-purple-dark,#0f2a4f);--o:var(--oe-gradient,#fd8c32);--s:var(--oe-surface,#fff);" +
    "--t:var(--oe-text,#1e293b);--m:var(--oe-text-muted,#64748b);--b:var(--oe-border,#e2e8f0)}" +
    "*{box-sizing:border-box}" +
    ".fab{position:fixed;right:16px;bottom:16px;z-index:2147483000;display:inline-flex;align-items:center;gap:10px;border:0;border-radius:999px;" +
    "padding:10px 18px 10px 10px;background:linear-gradient(135deg,var(--a),var(--ad));color:#fff;font:600 15px/1 system-ui,sans-serif;" +
    "box-shadow:0 10px 28px rgba(15,23,42,.28);cursor:pointer}" +
    ".fab .orb{width:34px;height:34px;border-radius:50%;display:grid;place-items:center;background:var(--o);color:#1e293b;font-size:18px}" +
    ".fab[aria-expanded=true] .lbl{display:none}.fab[aria-expanded=true]{padding:10px}" +
    ".fab .short{display:none}" +
    "@media (max-width:640px){.fab{padding:7px 14px 7px 7px;gap:8px}.fab .lbl{display:none}.fab .orb{width:40px;height:40px;font-size:20px}" +
    ".fab .short{display:inline;font:800 17px/1 system-ui,sans-serif;letter-spacing:.04em}.fab[aria-expanded=true] .short{display:none}.fab[aria-expanded=true]{padding:7px}}" +
    "button:focus-visible,textarea:focus-visible{outline:3px solid var(--o);outline-offset:2px}" +
    ".panel{position:fixed;right:16px;bottom:76px;z-index:2147483001;width:min(390px,calc(100vw - 32px));height:min(600px,calc(100vh - 120px));" +
    "display:flex;flex-direction:column;background:var(--s);color:var(--t);border:1px solid var(--b);border-radius:20px;" +
    "box-shadow:0 24px 60px rgba(15,23,42,.25);font:15px/1.5 system-ui,sans-serif;overflow:hidden;transform-origin:bottom right}" +
    ".panel[hidden]{display:none}" +
    ".head{display:flex;align-items:center;gap:12px;padding:14px 14px 14px 16px;background:linear-gradient(135deg,var(--a),var(--ad));color:#fff}" +
    ".head .orb{width:38px;height:38px;border-radius:50%;display:grid;place-items:center;background:var(--o);color:#1e293b;font-size:20px;flex:none;position:relative}" +
    ".head .orb::after{content:'';position:absolute;right:0;bottom:0;width:10px;height:10px;border-radius:50%;background:#22c55e;border:2px solid var(--ad)}" +
    ".head .who{flex:1;min-width:0}.head h2{margin:0;font-size:16px;line-height:1.2;color:#fff}.head p{margin:2px 0 0;font-size:13px;color:rgba(255,255,255,.8)}" +
    ".head button{border:0;background:rgba(255,255,255,.12);color:#fff;width:34px;height:34px;border-radius:50%;font-size:20px;line-height:1;cursor:pointer}" +
    ".log{flex:1;overflow:auto;padding:16px 14px 8px;display:flex;flex-direction:column;gap:10px;scroll-behavior:smooth}" +
    ".row{display:flex;gap:8px;align-items:flex-end}.row.me{justify-content:flex-end}" +
    ".av{width:28px;height:28px;border-radius:50%;flex:none;display:grid;place-items:center;background:var(--o);color:#1e293b;font-size:14px}" +
    ".msg{padding:10px 14px;border-radius:18px;max-width:82%;white-space:pre-wrap;overflow-wrap:anywhere}" +
    ".bot .msg{background:color-mix(in srgb,var(--a) 9%,var(--s));border-bottom-left-radius:6px}" +
    ".me .msg{background:var(--a);color:#fff;border-bottom-right-radius:6px}" +
    ".typing{display:inline-flex;gap:5px;align-items:center;padding:4px 0}" +
    ".typing i{width:8px;height:8px;border-radius:50%;background:var(--a);opacity:.35;animation:dot 1.2s infinite}" +
    ".typing i:nth-child(2){animation-delay:.2s}.typing i:nth-child(3){animation-delay:.4s}" +
    ".wait{display:block;margin-top:6px;font-size:13px;color:var(--m)}" +
    "@keyframes dot{0%,80%,100%{opacity:.25;transform:translateY(0)}40%{opacity:1;transform:translateY(-4px)}}" +
    ".chips[hidden]{display:none}.chips{display:flex;flex-wrap:wrap;gap:8px;padding:0 14px 10px 50px}" +
    ".chips button{border:1px solid color-mix(in srgb,var(--a) 35%,var(--b));background:var(--s);color:var(--a);border-radius:999px;" +
    "padding:7px 12px;font:500 14px/1.2 system-ui,sans-serif;cursor:pointer}" +
    ".chips button:hover{background:color-mix(in srgb,var(--a) 8%,var(--s))}" +
    ".form{display:flex;gap:8px;align-items:flex-end;margin:0 12px;padding:8px;border:1px solid var(--b);border-radius:16px;background:var(--s)}" +
    ".form:focus-within{border-color:var(--a)}" +
    ".form textarea{flex:1;resize:none;border:0;outline:0;min-height:24px;max-height:110px;padding:6px 6px;font:inherit;color:inherit;background:transparent}" +
    ".form button{flex:none;width:40px;height:40px;border:0;border-radius:12px;background:var(--o);color:#1e293b;font-size:18px;font-weight:700;cursor:pointer}" +
    ".form button[disabled]{opacity:.5;cursor:default}" +
    ".note{margin:0;padding:8px 16px 12px;color:var(--m);font-size:12.5px;text-align:center}" +
    "@media (prefers-reduced-motion:no-preference){.panel:not([hidden]){animation:pop .18s ease-out}.fab{transition:transform .15s}.fab:hover{transform:translateY(-2px)}" +
    "@keyframes pop{from{opacity:0;transform:translateY(8px) scale(.98)}to{opacity:1;transform:none}}}" +
    "@media (prefers-reduced-motion:reduce){.typing i{animation:none;opacity:.7}}";

  function el(tag, cls, text) {
    var n = doc.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  function ensureApi() {
    if (global.OuviescreviAPI) return Promise.resolve();
    return new Promise(function (resolve) {
      var s = doc.createElement("script");
      s.src = "/js/ouviescrevi-api.js?v=28";
      s.onload = s.onerror = function () { resolve(); };
      doc.head.appendChild(s);
    });
  }

  function mount() {
    if (doc.getElementById("oeHelpHost")) return;
    // Numa raiz separada (shadow DOM): as regras gerais de botões do site (.oe-page button…) não mexem na bolha.
    var host = el("div");
    host.id = "oeHelpHost";
    var root = host.attachShadow ? host.attachShadow({ mode: "open" }) : host;
    var style = el("style");
    style.textContent = css;
    root.appendChild(style);
    // O assistente substitui o botão de sugestões da página inicial (ocupava o mesmo canto do ecrã).
    // shortcut: tira-o daqui em vez de o apagar das 5 páginas iniciais; apagar o HTML e o suggestion-fab.js quando ninguém estiver a mexer nelas.
    ["fabSugestao", "sugestaoPanel"].forEach(function (id) { var n = doc.getElementById(id); if (n) n.remove(); });

    var fab = el("button", "fab");
    fab.type = "button";
    fab.setAttribute("aria-expanded", "false");
    fab.setAttribute("aria-controls", "oeHelpPanel");
    fab.setAttribute("aria-label", L.open);
    // no telemóvel só cabe a sigla («IA», «AI», «KI»), que é a 1.ª palavra do subtítulo
    fab.append(el("span", "orb", "✨"), el("span", "lbl", L.open), el("span", "short", L.sub.split(" ")[0]));

    var panel = el("section", "panel");
    panel.id = "oeHelpPanel";
    panel.hidden = true;
    panel.setAttribute("aria-label", L.title);
    var head = el("div", "head");
    var who = el("div", "who");
    who.append(el("h2", "", L.title), el("p", "", L.sub));
    var close = el("button", "", "×");
    close.type = "button";
    close.setAttribute("aria-label", L.close);
    var orb = el("span", "orb", "✨");
    orb.setAttribute("aria-hidden", "true");
    head.append(orb, who, close);
    var log = el("div", "log");
    log.setAttribute("role", "log");
    log.setAttribute("aria-live", "polite");
    var chips = el("div", "chips");
    var form = el("form", "form");
    var input = el("textarea");
    input.rows = 1;
    input.maxLength = 500;
    input.placeholder = L.ph;
    input.setAttribute("aria-label", L.ph);
    var send = el("button", "", "➤");
    send.type = "submit";
    send.setAttribute("aria-label", L.send);
    form.append(input, send);
    panel.append(head, log, chips, form, el("p", "note", L.note));
    root.append(panel, fab);
    doc.body.appendChild(host);

    // Sobe por cima do aviso de cookies (enquanto estiver aberto).
    function place() {
      var banner = doc.querySelector(".oe-cookie-banner");
      var extra = banner && !banner.hidden && banner.offsetHeight ? banner.offsetHeight : 0;
      var base = 16 + extra;
      fab.style.bottom = base + "px";
      panel.style.bottom = base + 66 + "px";
      // nunca sobe por cima do cabeçalho do site (~72 px) nem fica mais baixo do que 280 px
      panel.style.height = Math.max(280, Math.min(600, global.innerHeight - (base + 66) - 76)) + "px";
    }
    place();
    global.addEventListener("resize", place);
    // o aviso de cookies pode aparecer depois do assistente
    if (global.MutationObserver) new MutationObserver(place).observe(doc.body, { childList: true });
    doc.addEventListener("click", function () { global.setTimeout(place, 50); }, true);

    var history = [];
    var busy = false;

    function row(role) {
      var r = el("div", "row " + (role === "user" ? "me" : "bot"));
      if (role !== "user") {
        var av = el("span", "av", "✨");
        av.setAttribute("aria-hidden", "true");
        r.appendChild(av);
      }
      var m = el("div", "msg");
      r.appendChild(m);
      log.appendChild(r);
      log.scrollTop = log.scrollHeight;
      return m;
    }
    function say(role, text) { row(role).textContent = text; log.scrollTop = log.scrollHeight; }

    // Resposta a aparecer aos poucos (no máximo ~1,5 s), para parecer conversa e não um bloco de texto de repente.
    function reveal(box, text) {
      if (calm || text.length < 2) { box.textContent = text; return Promise.resolve(); }
      var step = Math.max(2, Math.ceil(text.length / 90)), i = 0;
      return new Promise(function (resolve) {
        (function tick() {
          i = Math.min(text.length, i + step);
          box.textContent = text.slice(0, i);
          log.scrollTop = log.scrollHeight;
          if (i < text.length) global.setTimeout(tick, 16); else resolve();
        })();
      });
    }

    // «A escrever…»: três pontos animados e uma frase que muda com o tempo de espera.
    function typing() {
      var box = row("assistant");
      var dots = el("span", "typing");
      dots.setAttribute("aria-hidden", "true");
      dots.append(el("i"), el("i"), el("i"));
      var wait = el("span", "wait", L.wait[0]);
      box.append(dots, wait);
      var marks = [3000, 8000, 15000, 25000], n = 0;
      var timers = marks.map(function (ms, k) { return global.setTimeout(function () { n = k + 1; wait.textContent = L.wait[n]; log.scrollTop = log.scrollHeight; }, ms); });
      return { box: box, stop: function () { timers.forEach(global.clearTimeout); box.textContent = ""; } };
    }

    say("assistant", L.hello);
    L.chips.forEach(function (q) {
      var b = el("button", "", q);
      b.type = "button";
      b.addEventListener("click", function () { ask(q); });
      chips.appendChild(b);
    });

    function toggle(open) {
      panel.hidden = !open;
      fab.setAttribute("aria-expanded", String(open));
      if (open) input.focus(); else fab.focus();
    }
    fab.addEventListener("click", function () { toggle(panel.hidden); });
    close.addEventListener("click", function () { toggle(false); });
    panel.addEventListener("keydown", function (e) { if (e.key === "Escape") toggle(false); });
    input.addEventListener("input", function () { input.style.height = "auto"; input.style.height = Math.min(110, input.scrollHeight) + "px"; });
    input.addEventListener("keydown", function (e) {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(input.value); }
    });
    form.addEventListener("submit", function (e) { e.preventDefault(); ask(input.value); });

    async function ask(question) {
      question = (question || "").trim();
      if (!question || busy) return;
      busy = true;
      send.disabled = true;
      chips.hidden = true;   // as sugestões só aparecem no início
      input.value = "";
      input.style.height = "auto";
      say("user", question);
      var t = typing();
      var answer = "";
      try {
        await ensureApi();
        var api = global.OuviescreviAPI;
        await api.init();
        var res = await fetch(api.getBase() + "/help-chat", {
          method: "POST",
          headers: api.authHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify(api.authJson({ question: question, history: history.slice(-6), lang: lang }))
        });
        var data = {};
        try { data = await res.json(); } catch (_) {}
        if (!res.ok) {
          answer = typeof data.detail === "string" ? data.detail : L.err;
        } else {
          answer = (data.answer || "").trim() || L.err;
          history.push({ role: "user", content: question }, { role: "assistant", content: answer });
        }
      } catch (_) {
        answer = L.err;
      }
      t.stop();
      await reveal(t.box, answer);
      busy = false;
      send.disabled = false;
      input.focus();
    }
  }

  global.OuviescreviHelp = { mount: mount };
  if (doc.readyState === "loading") doc.addEventListener("DOMContentLoaded", mount);
  else mount();
})(window);
