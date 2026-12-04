// Hover boxes for MathJax's \texttip{math}{note}.
//
// MathJax renders \texttip as <mjx-maction title="note">, which only gets the browser's native
// tooltip. Instead, build a real box for each note (styled like the theme's info admonitions in
// custom.css) and typeset it with MathJax, so the note can contain inline math written with the
// usual RST role (not $...$, which makes MathJax drop the note):
//
//     \texttip{p(\lambda)}{proportion of agents with risk factors :math:`\lambda`}
//
// :ref:`...` also works: _ext/mathtips.py resolves it at build time into a [[text|url]] marker,
// which becomes a link here. The box stays open while the mouse is over it, so links can be clicked.
window.addEventListener("load", function () {
  if (!window.MathJax || !MathJax.startup) return;

  function escapeHtml(text) {
    return text.replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }

  function place(tip, target) {
    var margin = 16;
    var rect = target.getBoundingClientRect();
    tip.style.maxWidth = Math.min(320, window.innerWidth - 2 * margin) + "px";
    var width = tip.offsetWidth;
    var left = Math.min(rect.left, window.innerWidth - margin - width);
    tip.style.left = Math.max(margin, left) + window.scrollX + "px";
    tip.style.top = rect.bottom + 6 + window.scrollY + "px";
  }

  MathJax.startup.promise.then(function () {
    var tips = [];
    document.querySelectorAll("mjx-maction[title]").forEach(function (el) {
      var note = el.getAttribute("title").replace(/\s+/g, " ").trim();
      el.removeAttribute("title");
      el.classList.add("mathtip-target");

      var tip = document.createElement("div");
      tip.className = "mathtip";
      tip.setAttribute("role", "tooltip");
      // :math:`...` -> \(...\), MathJax's inline math delimiters in Sphinx
      tip.innerHTML = escapeHtml(note)
        .replace(/:math:`([^`]+)`/g, "\\($1\\)")
        .replace(/\[\[([^|\]]+)\|([^\]]+)\]\]/g, '<a href="$2">$1</a>');
      document.body.appendChild(tip);
      tips.push(tip);

      // Hide after a short delay, cancelled if the mouse moves into the box (to click a link).
      var hideTimer = null;
      function show() {
        clearTimeout(hideTimer);
        if (!tip.classList.contains("mathtip--visible")) place(tip, el);
        tip.classList.add("mathtip--visible");
      }
      function hide() {
        hideTimer = setTimeout(function () {
          tip.classList.remove("mathtip--visible");
        }, 200);
      }
      el.addEventListener("mouseenter", show);
      el.addEventListener("mouseleave", hide);
      tip.addEventListener("mouseenter", show);
      tip.addEventListener("mouseleave", hide);
    });
    if (tips.length) MathJax.typesetPromise(tips);

    // An :anchor: inside math only exists once MathJax has rendered it, after the browser has
    // already handled the link's #target (so neither the scroll nor :target took effect).
    // Scroll to it and flash the equation now.
    var target = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (target && target.closest("mjx-container")) {
      target.scrollIntoView();
      var equation = target.closest("div.math");
      if (equation) equation.classList.add("anchor-flash");
    }
  });
});
