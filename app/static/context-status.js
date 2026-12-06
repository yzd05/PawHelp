(() => {
  "use strict";
  function create({ element, getContext, userId, intervalMs = 2000, timeoutMs = 4000, maxIdlePolls = 3 }) {
    let timer = null;
    let controller = null;
    let generation = 0;
    let idlePolls = 0;
    let disposed = false;

    const reset = () => {
      generation += 1;
      clearTimeout(timer);
      controller?.abort();
      element.hidden = true;
    };

    async function poll(token) {
      if (disposed || token !== generation) return;
      const ctx = getContext();
      if (!ctx.id || document.hidden) { element.hidden = true; return; }
      const req = (controller = new AbortController());
      const timeout = setTimeout(() => req.abort(), timeoutMs);
      const isCurrent = () => !disposed && token === generation && getContext().id === ctx.id && getContext().epoch === ctx.epoch;
      let summarizing = false;
      try {
        const res = await fetch(`/api/conversations/${ctx.id}/context-status`, {
          headers: { "X-Demo-User-Id": userId }, cache: "no-store", signal: req.signal,
        });
        if (!res.ok) throw new Error("context status unavailable");
        summarizing = (await res.json()).status === "summarizing";
      } catch {}
      if (isCurrent()) element.hidden = !summarizing;
      idlePolls = summarizing ? 0 : idlePolls + 1;
      clearTimeout(timeout);
      if (controller === req) controller = null;
      if (!disposed && token === generation && (summarizing || idlePolls < maxIdlePolls)) {
        timer = setTimeout(() => poll(token), intervalMs);
      }
    }

    const refresh = () => { if (!disposed) { idlePolls = 0; reset(); void poll(generation); } };
    const stop = () => { disposed = true; reset(); document.removeEventListener("visibilitychange", refresh); };
    document.addEventListener("visibilitychange", refresh);
    refresh();
    return { refresh, stop };
  }
  window.PawHelpContextStatus = { create };
})();
