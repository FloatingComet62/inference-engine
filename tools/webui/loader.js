// IRREGS: keep Open WebUI on the light theme (served as /static/loader.js; see `make webui`).
(() => {
  const light = () => {
    try { if (localStorage.theme !== 'light') localStorage.theme = 'light'; } catch (e) {}
    const html = document.documentElement;
    if (html.classList.contains('dark')) html.classList.remove('dark');
    if (!html.classList.contains('light')) html.classList.add('light');
  };
  light();
  new MutationObserver(light).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
})();
