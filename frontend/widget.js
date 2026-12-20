(function () {
  if (window.__aliCafeWidgetLoaded) return;
  window.__aliCafeWidgetLoaded = true;

  var scriptEl = document.currentScript;
  var baseUrl = window.location.origin;
  if (scriptEl && scriptEl.src) {
    try {
      baseUrl = new URL(scriptEl.src).origin;
    } catch (_) {}
  }

  var host = document.createElement("div");
  host.id = "ali-cafe-widget-root";
  var shadow = host.attachShadow({ mode: "open" });

  var style = document.createElement("style");
  style.textContent = [
    ".ac-launcher {",
    "  position: fixed; right: 20px; bottom: 20px; z-index: 2147483000;",
    "  display: inline-flex; align-items: center; gap: 8px;",
    "  padding: 12px 18px; border-radius: 999px; border: none;",
    "  background: #2C1A12; color: #FFFAF3; font: 600 14px/1.2 -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;",
    "  box-shadow: 0 10px 28px rgba(44, 26, 18, 0.28); cursor: pointer;",
    "}",
    ".ac-launcher:hover { background: #462D21; }",
    ".ac-drawer {",
    "  position: fixed; right: 20px; bottom: 76px; z-index: 2147483000;",
    "  width: min(390px, calc(100vw - 24px)); height: min(600px, calc(100vh - 104px));",
    "  border-radius: 18px; overflow: hidden; border: 1px solid #E5D9C8;",
    "  box-shadow: 0 18px 46px rgba(44, 26, 18, 0.25); background: #FAF5EE;",
    "  display: none;",
    "}",
    ".ac-drawer.open { display: block; }",
    ".ac-frame { width: 100%; height: 100%; border: none; }"
  ].join("\n");

  var drawer = document.createElement("div");
  drawer.className = "ac-drawer";
  drawer.setAttribute("role", "dialog");
  drawer.setAttribute("aria-label", "Ali Cafe Assistant");

  var iframe = document.createElement("iframe");
  iframe.className = "ac-frame";
  iframe.title = "Ali Cafe Assistant";
  iframe.src = baseUrl + "/?embed=1";
  drawer.appendChild(iframe);

  var btn = document.createElement("button");
  btn.className = "ac-launcher";
  btn.type = "button";
  btn.textContent = "Ask Ali Cafe";
  btn.addEventListener("click", function () {
    var open = drawer.classList.toggle("open");
    btn.textContent = open ? "Close Chat" : "Ask Ali Cafe";
  });

  shadow.appendChild(style);
  shadow.appendChild(drawer);
  shadow.appendChild(btn);
  document.body.appendChild(host);
})();
