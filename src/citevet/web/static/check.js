/*
 * Follows a running check on its page: its place in the queue, then each result as it
 * arrives, from the check's event stream. When the check is done, or has failed, the page
 * reloads and the server shows the report or the reason.
 */
(function () {
  "use strict";

  var live = document.getElementById("live");
  if (!live || typeof window.EventSource !== "function") {
    return;
  }
  var status = document.getElementById("status");
  var progress = document.getElementById("progress");
  var list = document.getElementById("results");
  var seen = {};
  var lastSaid = 0;
  var pending = null;
  var timer = null;
  var PAUSE = 3000;

  Array.prototype.forEach.call(list.querySelectorAll("li[data-index]"), function (item) {
    seen[item.getAttribute("data-index")] = true;
  });

  function plural(count, word) {
    return count + " " + word + (count === 1 ? "" : "s");
  }

  // Screen readers announce the status line each time it changes, so it changes at most
  // every few seconds; the progress bar and the list of results update at once.
  function say(text, now) {
    var elapsed = Date.now() - lastSaid;
    if (now || elapsed >= PAUSE) {
      status.textContent = text;
      lastSaid = Date.now();
      pending = null;
      return;
    }
    pending = text;
    if (timer === null) {
      timer = window.setTimeout(function () {
        timer = null;
        if (pending !== null) {
          say(pending, true);
        }
      }, PAUSE - elapsed);
    }
  }

  function counted(done, total) {
    if (typeof total === "number" && total > 0) {
      progress.max = total;
      progress.value = Math.min(done, total);
      say("Checked " + done + " of " + plural(total, "reference") + ".", false);
    }
  }

  function read(event) {
    try {
      return JSON.parse(event.data);
    } catch (error) {
      return null;
    }
  }

  function append(parent, tag, className, text) {
    var child = document.createElement(tag);
    child.className = className;
    child.textContent = text === null || text === undefined ? "" : String(text);
    parent.appendChild(child);
  }

  function show(result) {
    var key = String(result.index);
    if (seen[key]) {
      return;
    }
    seen[key] = true;
    var item = document.createElement("li");
    item.className = "live-item";
    if (/^cv-[a-z-]+$/.test(result.tone || "")) {
      item.classList.add(result.tone);
    }
    item.setAttribute("data-index", key);
    append(item, "span", "cv-verdict", result.label);
    append(item, "code", "cv-key", result.id);
    if (result.where) {
      append(item, "span", "cv-where", result.where);
    }
    if (result.title) {
      append(item, "span", "live-title", result.title);
    }
    append(item, "span", "live-summary", result.summary);
    list.appendChild(item);
  }

  var source = new EventSource(live.getAttribute("data-events"));

  source.addEventListener("queued", function (event) {
    var data = read(event);
    if (!data) {
      return;
    }
    if (data.position > 0) {
      say("Waiting in line: " + plural(data.position, "check") + " ahead of yours.", false);
    } else {
      say("Starting…", false);
    }
  });

  source.addEventListener("progress", function (event) {
    var data = read(event);
    if (!data) {
      return;
    }
    if (typeof data.total === "number") {
      counted(data.done, data.total);
    } else {
      say("Reading the references…", false);
    }
  });

  source.addEventListener("result", function (event) {
    var data = read(event);
    if (!data || !data.result) {
      return;
    }
    show(data.result);
    counted(data.done, data.total);
  });

  function finish(text) {
    source.close();
    say(text, true);
    window.location.reload();
  }

  source.addEventListener("done", function () {
    finish("Done. Loading the report…");
  });

  source.addEventListener("failed", function () {
    finish("The check could not finish.");
  });

  source.addEventListener("error", function () {
    if (source.readyState === EventSource.CLOSED) {
      // The server refused the stream; reloading by hand shows where the check stands.
      say("Lost contact with the server. Reload the page to see how far the check has got.", true);
    } else {
      say("Connection lost; trying again…", false);
    }
  });
})();
