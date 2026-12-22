// before first paint: the stored theme (none = follow the system)
try { const t = localStorage.getItem("photonflux_theme"); if (t) document.documentElement.dataset.theme = t; } catch {}
