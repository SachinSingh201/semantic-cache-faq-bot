(function () {
  "use strict";

  function $(id) {
    return document.getElementById(id);
  }

  function say(el, text, cls) {
    if (!el) return;
    el.textContent = text || "";
    el.className = cls || "";
  }

  function initMobileMenu() {
    var toggle = $("menu");
    var nav = $("nav");
    if (!toggle || !nav) return;
    toggle.addEventListener("click", function () {
      var open = nav.classList.toggle("open");
      toggle.setAttribute("aria-expanded", String(open));
    });
  }

  function initBars() {
    document.querySelectorAll(".bar i[data-w]").forEach(function (bar) {
      var w = parseFloat(bar.getAttribute("data-w") || "0");
      bar.style.width = Math.max(0, Math.min(100, w)) + "%";
    });
  }

  function initHashRouter() {
    var homeSection = $("v-home");
    if (!homeSection) return;
    var routes = ["home", "console", "architecture", "benchmarks", "inspector", "about"];
    var names = {
      home: "Home",
      console: "Live Console",
      architecture: "Architecture",
      benchmarks: "Benchmarks",
      inspector: "Cache Inspector",
      about: "About",
      "404": "Page not found"
    };

    function applyRoute() {
      var h = (window.location.hash || "#home").slice(1);
      var r = routes.indexOf(h) > -1 ? h : "404";
      routes.concat(["404"]).forEach(function (name) {
        var el = $("v-" + name);
        if (el) el.hidden = name !== r;
      });
      document.querySelectorAll("#nav a[data-r]").forEach(function (a) {
        if (a.getAttribute("data-r") === r) {
          a.setAttribute("aria-current", "page");
        } else {
          a.removeAttribute("aria-current");
        }
      });
      document.title = (names[r] || "Home") + " | ZonMart Semantic Cache Demo";
      var nav = $("nav");
      var menu = $("menu");
      if (nav) nav.classList.remove("open");
      if (menu) menu.setAttribute("aria-expanded", "false");
      if (r === "inspector") {
        loadInspector();
      }
      window.scrollTo(0, 0);
    }

    window.addEventListener("hashchange", applyRoute);
    applyRoute();
  }

  function addMessage(cls, text, note) {
    var msgs = $("msgs");
    if (!msgs) return;
    var d = document.createElement("div");
    d.className = "m " + cls;
    d.textContent = text;
    if (note) {
      var sm = document.createElement("small");
      sm.textContent = note;
      d.appendChild(sm);
    }
    msgs.appendChild(d);
    msgs.scrollTop = msgs.scrollHeight;
  }

  async function loadInspector() {
    var box = $("ents");
    var countEl = $("n-ent");
    if (!box) return;
    try {
      var res = await fetch("/api/cache");
      var data = await res.json();
      var entries = data.entries || [];
      if (countEl) countEl.textContent = String(entries.length);
      var iN = $("i-n");
      if (iN) iN.textContent = String(entries.length);
      box.textContent = "";
      if (!entries.length) {
        var p = document.createElement("p");
        p.className = "muted";
        p.textContent = "Nothing saved yet. Ask a question in the Live Console first.";
        box.appendChild(p);
        return;
      }
      entries.forEach(function (c) {
        var card = document.createElement("div");
        card.className = "entry";
        var title = document.createElement("b");
        title.textContent = c.question;
        card.appendChild(title);

        var dl = document.createElement("dl");
        var savedAt = c.created_at ? new Date(c.created_at * 1000).toLocaleTimeString() : "n/a";
        [
          ["Answer", c.answer],
          ["Entry ID", c.entry_id],
          ["Topic", c.faq_id],
          ["Saved at", savedAt],
          ["Embedding", "384-d unit vector (FAISS IndexFlatIP)"]
        ].forEach(function (pair) {
          var dt = document.createElement("dt");
          var dd = document.createElement("dd");
          dt.textContent = pair[0];
          dd.textContent = String(pair[1]);
          dl.appendChild(dt);
          dl.appendChild(dd);
        });
        card.appendChild(dl);

        var del = document.createElement("button");
        del.type = "button";
        del.textContent = "Delete entry";
        del.addEventListener("click", async function () {
          await fetch("/api/cache/" + encodeURIComponent(c.entry_id), { method: "DELETE" });
          loadInspector();
        });
        card.appendChild(del);
        box.appendChild(card);
      });
    } catch (_err) {
      box.textContent = "Could not load cache entries.";
    }
  }

  function initConsole() {
    var form = $("ask-form");
    if (!form) return;
    var input = $("question-input");
    var thresholdSel = $("threshold-select");
    var prefSel = $("preference-select");
    var submitBtn = $("ask-submit");
    var statusEl = $("status");

    async function sendQuestion(text) {
      var q = (text || "").trim();
      if (!q) {
        say(statusEl, "Type a question before sending.", "err");
        return;
      }
      if (input) input.value = "";
      say(statusEl, "");
      addMessage("u", q);
      submitBtn.disabled = true;
      try {
        var res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: q,
            threshold: parseFloat(thresholdSel ? thresholdSel.value : "0.85"),
            preference: prefSel ? prefSel.value : "concise"
          })
        });
        var data = await res.json();
        if (!res.ok) {
          say(statusEl, data.detail || "Something went wrong.", "err");
          return;
        }
        var isHit = data.status === "hit";
        addMessage("b", data.answer, isHit ? "Answered from saved replies" : "");
        $("i-res").textContent = isHit ? "Hit" : "Miss";
        $("i-sim").textContent = data.similarity ? Number(data.similarity).toFixed(2) : "n/a";
        $("i-lat").textContent = data.latency_ms + " ms";
        $("i-tok").textContent = String(data.tokens_used);
        $("i-src").textContent = data.provider;
        $("i-grd").textContent = data.guard_triggered || "none";
        if (typeof data.cache_entries === "number") {
          $("i-n").textContent = String(data.cache_entries);
        }
        if (isHit) {
          say(statusEl, "Answered from the cache. No LLM tokens used.", "ok");
        } else if (data.cached_after_miss) {
          say(statusEl, "New answer saved to the cache.", "ok");
        } else {
          say(statusEl, "Answered live without caching (" + (data.guard_triggered || "miss") + ").", "ok");
        }
      } catch (_err) {
        say(statusEl, "Network error reaching server.", "err");
      } finally {
        submitBtn.disabled = false;
      }
    }

    form.addEventListener("submit", function (e) {
      e.preventDefault();
      sendQuestion(input ? input.value : "");
    });

    document.querySelectorAll(".sample-chip").forEach(function (btn) {
      btn.addEventListener("click", function () {
        sendQuestion(btn.getAttribute("data-q") || "");
      });
    });

    var clrBtn = $("clr");
    if (clrBtn) {
      clrBtn.addEventListener("click", async function () {
        await fetch("/api/cache/clear", { method: "POST" });
        loadInspector();
        say(statusEl, "Cache cleared.", "ok");
      });
    }
  }

  function initAuth() {
    var form = $("login-form");
    if (form) {
      var emailEl = $("login-email");
      var passEl = $("login-password");
      var alertEl = $("login-alert");
      document.querySelectorAll(".demo-fill").forEach(function (btn) {
        btn.addEventListener("click", function () {
          emailEl.value = btn.getAttribute("data-email") || "";
          passEl.value = btn.getAttribute("data-pass") || "";
        });
      });
      form.addEventListener("submit", async function (e) {
        e.preventDefault();
        var res = await fetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email: (emailEl.value || "").trim(), password: passEl.value || "" })
        });
        var data = await res.json();
        if (!res.ok) {
          say(alertEl, data.detail || "Sign-in failed.", "err");
          return;
        }
        say(alertEl, "Signed in as " + data.display_name + ".", "ok");
        setTimeout(function () { window.location.href = data.role === "admin" ? "/admin" : "/#home"; }, 500);
      });
    }

    var logoutBtn = $("logout-btn");
    if (logoutBtn) {
      logoutBtn.addEventListener("click", async function () {
        await fetch("/api/auth/logout", { method: "POST" });
        window.location.reload();
      });
    }

    var clearAdmin = $("clear-cache-btn");
    if (clearAdmin) {
      clearAdmin.addEventListener("click", async function () {
        var res = await fetch("/api/admin/cache/clear", { method: "POST" });
        var data = await res.json();
        say($("admin-alert"), data.message || "Cache cleared.", res.ok ? "ok" : "err");
        if (typeof data.entries === "number" && $("cache-entry-count")) {
          $("cache-entry-count").textContent = String(data.entries);
        }
      });
    }

    var adminLogout = $("admin-logout-btn");
    if (adminLogout) {
      adminLogout.addEventListener("click", async function () {
        await fetch("/api/auth/logout", { method: "POST" });
        window.location.href = "/login";
      });
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    initMobileMenu();
    initBars();
    initHashRouter();
    initConsole();
    initAuth();
  });
})();
