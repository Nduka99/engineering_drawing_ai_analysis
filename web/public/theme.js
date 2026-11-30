// Applies the saved or system theme before the page paints, so it never flashes the wrong one.
// Loaded as a file (not inline) so the Content Security Policy allows it as same-origin.
(function () {
  var theme = null;
  try {
    theme = localStorage.getItem("theme");
  } catch {
    theme = null;
  }
  if (theme !== "light" && theme !== "dark") {
    theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  document.documentElement.dataset.theme = theme;
})();
