/* Subtle background conversation-organization indicator: never blocks user input. */
(function () {
  "use strict";
  function create({ element, getContext, userId, intervalMs = 2000, timeoutMs = 4000, maxIdlePolls = 3 }) {
    let timer = null;
    let controller = null;
    let generation = 0;
    let idlePolls = 0;
    let disposed = false;
    async function poll(token) {
      if (disposed || token !== generation) return;
      const context = getContext();
      if (!context.id || document.hidden) {
        element.hidden = true;
        return;
      }
      const request = new AbortController();
      controller = request;
      const timeout = setTimeout(() => request.abort(), timeoutMs);
      const isCurrent = () =>
        !disposed &&
        token === generation &&
        getContext().id === context.id &&
        getContext().epoch === context.epoch;
      let shouldContinue = false;
      try {
        const response = await fetch(`/api/conversations/${context.id}/context-status`, {
          headers: { "X-Demo-User-Id": userId },
          cache: "no-store",
          signal: request.signal,
        });
        if (!response.ok) throw new Error("context status unavailable");
        const status = await response.json();
        const summarizing = status.status === "summarizing";
        if (isCurrent()) element.hidden = !summarizing;
        if (summarizing) {
          idlePolls = 0;
          shouldContinue = true;
        } else {
          idlePolls += 1;
          shouldContinue = idlePolls < maxIdlePolls;
        }
      } catch (_) {
        if (isCurrent()) element.hidden = true;
        idlePolls += 1;
        shouldContinue = idlePolls < maxIdlePolls;
      } finally {
        clearTimeout(timeout);
        if (controller === request) controller = null;
        if (!disposed && token === generation && shouldContinue) {
          timer = setTimeout(() => poll(token), intervalMs);
        }
      }
    }
    function refresh() {
      if (disposed) return;
      generation += 1;
      idlePolls = 0;
      clearTimeout(timer);
      if (controller) controller.abort();
      element.hidden = true;
      void poll(generation);
    }
    function stop() {
      disposed = true;
      generation += 1;
      clearTimeout(timer);
      if (controller) controller.abort();
      element.hidden = true;
      document.removeEventListener("visibilitychange", refresh);
    }
    document.addEventListener("visibilitychange", refresh);
    refresh();
    return { refresh, stop };
  }
  window.PawHelpContextStatus = { create };
})();
