// ===== MATCH THESE TO YOUR BACKEND =====
const API_URL = "http://127.0.0.1:8000/predict";

// [request key, label, type/options, min, max, hint]
const GROUPS = {
  "Personal details": [
    ["Geography", "Country", ["France", "Germany", "Spain"]],
    ["Gender", "Gender", ["Female", "Male"]],
    ["Age", "Age", "int", 18, 100, "In years"]
  ],
  "Financial details": [
    ["CreditScore", "Credit score", "int", 300, 850, "300 to 850"],
    ["Balance", "Account balance", "number", 0, 10000000, "Current balance"],
    ["EstimatedSalary", "Estimated salary", "number", 0, 10000000, "Yearly"]
  ],
  "Relationship with the bank": [
    ["Tenure", "Tenure", "int", 0, 10, "Years with the bank"],
    ["NumOfProducts", "Number of products", "int", 1, 4, "1 to 4"],
    ["HasCrCard", "Has a credit card?", [["1", "Yes"], ["0", "No"]]],
    ["IsActiveMember", "Active member?", [["1", "Yes"], ["0", "No"]]]
  ]
};
// =======================================

const $ = id => document.getElementById(id);
const FIELDS = Object.values(GROUPS).flat();

function control([key, label, type, min, max, hint]) {
  let input;
  if (Array.isArray(type)) {
    const options = type.map(o => Array.isArray(o) ? o : [o, o])
      .map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
    input = `<select id="${key}" name="${key}"><option value="">Select</option>${options}</select>`;
  } else {
    input = `<input id="${key}" name="${key}" type="number" min="${min}" ${max != null ? `max="${max}"` : ""} step="${type === "int" ? 1 : "any"}" placeholder="Enter ${label.toLowerCase()}">`;
  }
  return `<label>${label}${input}<small id="${key}-msg" data-hint="${hint || ""}">${hint || ""}</small></label>`;
}

$("fields").innerHTML = Object.entries(GROUPS)
  .map(([name, list]) => `<fieldset><legend>${name}</legend>${list.map(control).join("")}</fieldset>`).join("");

// Re-validate fields as the user edits them so error states clear immediately
FIELDS.forEach(field => {
  const el = $(field[0]);
  const eventName = el.tagName === "SELECT" ? "change" : "input";
  el.addEventListener(eventName, () => {
    if (el.getAttribute("aria-invalid") === "true") check(field);
  });
  el.addEventListener("blur", () => check(field));
});

function check([key]) {
  const el = $(key), msg = $(key + "-msg"), v = el.validity;
  let error = "";
  if (el.value === "") error = "This field is required.";
  else if (v.rangeUnderflow) error = `Enter ${el.min} or more.`;
  else if (v.rangeOverflow) error = `Enter ${el.max} or less.`;
  else if (v.stepMismatch) error = "Enter a whole number.";
  el.setAttribute("aria-invalid", Boolean(error));
  msg.textContent = error || msg.dataset.hint;
  msg.className = error ? "error" : "";
  return !error;
}

let timer;
function toast(text, failed) {
  $("toast").textContent = text;
  $("toast").className = failed ? "show fail" : "show";
  clearTimeout(timer);
  timer = setTimeout(() => $("toast").className = "", 5000);
}

// Parse FastAPI /predict JSON response directly
function parse(data) {
    const p = Number(data.churn_probability);
    const pred = Number(data.prediction);
    if (!Number.isFinite(p) || p < 0 || p > 1 || (pred !== 0 && pred !== 1)) {
      throw new Error("Unrecognised response: " + JSON.stringify(data));
    }
    return { risk: pred === 1, p };
  }

  function show({ risk, p }) {
    const box = $("result");
    box.hidden = false;
    box.classList.toggle("risk", risk);
    $("label").textContent = risk ? "⚠ Likely to leave" : "✓ Likely to stay";
    $("explain").textContent = risk
      ? "The model places this customer in the churn group. Consider following up."
      : "The model places this customer in the retained group.";
    $("meter").hidden = false;
    $("percent").textContent = (p * 100).toFixed(1) + "%";
    $("bar").style.width = "0%";
    requestAnimationFrame(() => {
      $("bar").style.width = (p * 100).toFixed(1) + "%";
    });
    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  let request;
  $("form").addEventListener("submit", async e => {
    e.preventDefault();
    const bad = FIELDS.filter(f => !check(f));
    if (bad.length) return $(bad[0][0]).focus();

    const body = {};
      FIELDS.forEach(([key, , type]) => {
        const v = $(key).value.trim();
        const isNumeric = type === "int" || type === "number" || key === "HasCrCard" || key === "IsActiveMember";
        body[key] = isNumeric ? Number(v) : v;
      });

      const button = $("submit");
      button.disabled = true;
      button.classList.add("loading");
      button.textContent = "Predicting";
      $("result").hidden = true;
      request = new AbortController();
      const current = request;
      const timeout = setTimeout(() => current.abort("timeout"), 60000);
      try {
        const res = await fetch(API_URL, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
          signal: current.signal
        });
        const data = await res.json().catch(() => null);
        if (!res.ok) {
          const detail = data?.details?.join(" | ") || data?.error || data?.detail || `HTTP ${res.status}`;
          throw new Error(detail);
        }
        show(parse(data));
        toast("Prediction ready");
      } catch (err) {
        console.error(err);
        if (current.signal.reason !== "reset") {
          const message = err instanceof TypeError
            ? "Cannot reach the API. Check that it is running and allows CORS."
            : (current.signal.reason === "timeout" ? "Request timed out. The server may still be waking up — please try again." : (err.message || "Prediction failed."));
          toast(message, true);
        }
      } finally {
        clearTimeout(timeout);
        button.disabled = false;
        button.classList.remove("loading");
        button.textContent = "Predict";
      }
    });

    $("form").addEventListener("reset", () => {
      request?.abort("reset");
      $("result").hidden = true;
      $("bar").style.width = "0%";
      FIELDS.forEach(([key]) => {
        $(key).removeAttribute("aria-invalid");
        $(key + "-msg").textContent = $(key + "-msg").dataset.hint;
        $(key + "-msg").className = "";
      });
    });

    $("again").addEventListener("click", () => {
      $("form").reset();
      $("predict").scrollIntoView();
    });