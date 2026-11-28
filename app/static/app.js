(() => {
  const $ = (id) => document.getElementById(id);
  const log = $("log"), form = $("form"), input = $("q"), send = $("send");
  const EXAMPLES = ["How do I undo a published commit?", "How do I keep data after a container is removed?", "What does a foreign key do?", "How do I protect an endpoint in FastAPI?", "What is the capital of Peru?"];
  let own = false;

  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };

  function highlight(node, text, terms) {
    // Build <mark> nodes with textContent only: document text is never parsed as HTML.
    const re = terms.length ? new RegExp("\\b(" + terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "gi") : null;
    if (!re) { node.textContent = text; return; }
    text.split(re).forEach((part, i) => {
      if (i % 2 === 1) node.appendChild(el("mark", "", part));
      else if (part) node.appendChild(document.createTextNode(part));
    });
  }

  const terms = (q) => [...new Set(q.toLowerCase().match(/[a-z0-9]{4,}/g) || [])];

  function addQuestion(text) {
    $("empty")?.remove();
    log.appendChild(el("div", "msg q", text));
    log.scrollTop = log.scrollHeight;
  }

  function addPending() {
    const box = el("div", "msg a");
    box.appendChild(el("span", "meta dots", "Searching the documents"));
    log.appendChild(box);
    log.scrollTop = log.scrollHeight;
    return box;
  }

  function render(box, q, data, ms) {
    box.replaceChildren();
    box.appendChild(el("span", "badge " + (data.grounded ? "ok" : "no"), data.grounded ? "Grounded in the documents" : "Not found in the documents"));
    box.appendChild(el("p", "answer", data.answer));
    box.appendChild(el("div", "meta", `${data.sources.length} passage(s) · ${ms} ms`));
    if (data.sources.length) {
      const d = el("details");
      d.open = data.grounded;
      d.appendChild(el("summary", "", "Show the passages used"));
      const t = terms(q);
      data.sources.forEach((s, i) => {
        const card = el("div", "src");
        const head = el("div");
        head.appendChild(el("b", "", `[${i + 1}] ${s.source} › ${s.heading}`));
        head.appendChild(el("span", "sc", "score " + s.score));
        const p = el("p");
        highlight(p, s.text, t);
        card.append(head, p);
        d.appendChild(card);
      });
      box.appendChild(d);
    }
    log.scrollTop = log.scrollHeight;
  }

  function renderError(box, msg) {
    box.replaceChildren(el("span", "err", msg));
  }

  function ownDocs() {
    const text = $("own-text").value.trim();
    if (!own) return null;
    if (!text) return { error: "Paste some text or choose a file first." };
    if (text.length > 50000) return { error: "That text is longer than 50,000 characters." };
    return { docs: [{ name: $("own-name").value.trim() || "my-notes.md", text }] };
  }

  async function ask(q) {
    const extra = ownDocs();
    if (extra && extra.error) {
      // Nothing to search yet: tell the visitor where to fix it, keep the question in the box.
      const hint = $("own-hint");
      hint.textContent = extra.error;
      hint.hidden = false;
      $("own-text").focus();
      input.value = q;
      return;
    }
    $("own-hint").hidden = true;
    addQuestion(q);
    const box = addPending();
    send.disabled = true;
    const t0 = performance.now();
    try {
      const body = { question: q, k: 3 };
      if (extra) body.documents = extra.docs;
      const r = await fetch("/ask", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      if (!r.ok) throw new Error(r.status === 422 ? "The question or the text was rejected (too short or too long)." : "The server could not answer (" + r.status + "). Try again.");
      render(box, q, await r.json(), Math.round(performance.now() - t0));
    } catch (e) {
      renderError(box, e.message || "Network error.");
    } finally {
      send.disabled = false;
      input.focus();
    }
  }

  function setMode(isOwn) {
    own = isOwn;
    $("m-own").classList.toggle("on", own);
    $("m-sample").classList.toggle("on", !own);
    $("own-box").hidden = !own;
    $("sample-box").hidden = own;
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (q.length < 3) return;
    input.value = "";
    ask(q);
  });
  $("m-sample").addEventListener("click", () => setMode(false));
  $("m-own").addEventListener("click", () => setMode(true));
  $("own-file").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    if (f.size > 50000) { alert("Please choose a file under 50 KB."); e.target.value = ""; return; }
    $("own-name").value = f.name.slice(0, 80);
    $("own-text").value = await f.text();
    $("own-hint").hidden = true;
  });

  EXAMPLES.forEach((q) => {
    const b = el("button", "chip", q);
    b.type = "button";
    b.addEventListener("click", () => { setMode(false); ask(q); });
    $("chips").appendChild(b);
  });

  fetch("/documents").then((r) => r.json()).then((docs) => {
    docs.forEach((d) => {
      const li = el("li", "", d.name);
      li.appendChild(el("span", "", d.chunks + " passages"));
      $("docs").appendChild(li);
    });
  }).catch(() => {});

  // Shareable link: /?q=How do I undo a published commit?
  const shared = (new URLSearchParams(location.search).get("q") || "").trim().slice(0, 500);
  if (shared.length >= 3) ask(shared);
})();
